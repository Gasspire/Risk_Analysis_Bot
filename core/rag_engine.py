import hashlib
import logging
import os
import threading
from typing import Dict, List, Optional, Set

from langchain_chroma import Chroma
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    BASE_URL,
    CHROMA_PERSIST_DIR,
    CORE_KB_DIR,
    EMBEDDING_MODEL,
    LLM_REQUEST_TIMEOUT,
    RAG_SCORE_THRESHOLD,
)
from storage.file_utils import (
    read_text_with_fallback,
    save_text_documents_confined,
)

logger = logging.getLogger(__name__)


class RAGEngine:
    """
    Vector Store manager for the Knowledge Base and dynamically uploaded documents.
    Completely decoupled from Streamlit or any other UI framework.
    """

    def __init__(
        self,
        persist_dir: str = CHROMA_PERSIST_DIR,
        core_kb_dir: str = CORE_KB_DIR,
        embedding_model: str = EMBEDDING_MODEL,
        base_url: str = BASE_URL,
        score_threshold: Optional[float] = RAG_SCORE_THRESHOLD,
        request_timeout: float = LLM_REQUEST_TIMEOUT,
    ) -> None:
        self.persist_dir = persist_dir
        self.core_kb_dir = core_kb_dir
        self.score_threshold = score_threshold
        self.request_timeout = request_timeout
        self.embeddings = OllamaEmbeddings(
            model=embedding_model,
            base_url=base_url,
            client_kwargs={"timeout": request_timeout},
        )
        self._vectorstore: Optional[Chroma] = None
        self._lock = threading.RLock()

    @staticmethod
    def _compute_chunk_id(
        source: str,
        chunk_index: int,
        content: str,
    ) -> str:
        """Compute a deterministic SHA-256 ID for a document chunk."""
        clean_source = (
            os.path.basename(source.strip()) if source and source.strip() else "unknown"
        )
        if not clean_source:
            clean_source = "unknown"
        payload = f"{clean_source}::{chunk_index}::{content.strip()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @staticmethod
    def _split_documents_with_indices(docs: List[Document]) -> List[Document]:
        """Split documents while preserving the relative chunk_index per document."""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200
        )
        indexed_splits: List[Document] = []
        for doc in docs:
            doc_splits = text_splitter.split_documents([doc])
            for idx, split in enumerate(doc_splits):
                split.metadata = dict(split.metadata)
                split.metadata["chunk_index"] = idx
                indexed_splits.append(split)
        return indexed_splits

    def _add_splits_idempotent(
        self, vectorstore: Chroma, splits: List[Document]
    ) -> int:
        """
        Insert chunks into the vectorstore using deterministic SHA-256 IDs,
        deduplicating chunks with the same ID within the same call.
        """
        if not splits:
            return 0

        source_counters: Dict[str, int] = {}
        unique_splits: List[Document] = []
        unique_ids: List[str] = []
        seen_ids: Set[str] = set()

        for split in splits:
            raw_source = str(split.metadata.get("source", "")) if split.metadata else ""
            clean_source = (
                os.path.basename(raw_source.strip())
                if raw_source and raw_source.strip()
                else "unknown"
            )
            if not clean_source:
                clean_source = "unknown"

            if split.metadata and "chunk_index" in split.metadata:
                chunk_index = int(split.metadata["chunk_index"])
            else:
                chunk_index = source_counters.get(clean_source, 0)
                source_counters[clean_source] = chunk_index + 1

            chunk_id = self._compute_chunk_id(
                source=clean_source,
                chunk_index=chunk_index,
                content=split.page_content,
            )
            if chunk_id in seen_ids:
                continue

            seen_ids.add(chunk_id)
            unique_splits.append(split)
            unique_ids.append(chunk_id)

        if unique_splits:
            vectorstore.add_documents(documents=unique_splits, ids=unique_ids)

        return len(unique_splits)

    def _is_collection_empty(self, vectorstore: Chroma) -> bool:
        """
        Determina se la collezione Chroma è vuota.
        Usa il conteggio reale della collezione se disponibile come int,
        altrimenti ripiega sul check della persist_dir (compatibilità MagicMock).
        """
        collection = getattr(vectorstore, "_collection", None)
        if collection is not None and hasattr(collection, "count"):
            try:
                count = collection.count()
                if isinstance(count, int) and not isinstance(count, bool):
                    return count == 0
            except Exception as exc:
                logger.warning("Failed to query Chroma collection count: %s", exc)

        return not (os.path.exists(self.persist_dir) and os.listdir(self.persist_dir))

    @staticmethod
    def _read_text_with_fallback(file_path: str) -> Optional[str]:
        """Legge un file di testo provando utf-8-sig e poi cp1252."""
        return read_text_with_fallback(
            file_path, encodings=("utf-8-sig", "cp1252"), fallback_errors=None
        )

    def _load_files_resilient(self, extension: str) -> List[Document]:
        """Carica singolarmente i file con una data estensione tollerando file corrotti."""
        docs: List[Document] = []
        for root, _, files in os.walk(self.core_kb_dir):
            for filename in sorted(files):
                if not filename.lower().endswith(extension):
                    continue
                file_path = os.path.join(root, filename)
                content = self._read_text_with_fallback(file_path)
                if content is not None and content.strip():
                    docs.append(
                        Document(
                            page_content=content,
                            metadata={"source": filename},
                        )
                    )
        return docs

    def _load_core_kb_documents(self) -> List[Document]:
        """Carica i documenti della knowledge base core marcandoli con scope='core'."""
        docs: List[Document] = []
        for pattern, ext in (("**/*.txt", ".txt"), ("**/*.md", ".md")):
            try:
                loader = DirectoryLoader(
                    self.core_kb_dir,
                    glob=pattern,
                    loader_cls=TextLoader,
                    loader_kwargs={"encoding": "utf-8"},
                )
                loaded = loader.load()
                for doc in loaded:
                    meta = dict(doc.metadata) if doc.metadata else {}
                    raw_src = str(meta.get("source", ""))
                    meta["source"] = os.path.basename(raw_src) if raw_src else "unknown"
                    doc.metadata = meta
                docs.extend(loaded)
            except Exception as exc:
                logger.error(
                    "Failed to load knowledge base files matching '%s' from '%s': %s",
                    pattern,
                    self.core_kb_dir,
                    exc,
                )
                docs.extend(self._load_files_resilient(ext))
        return docs

    @staticmethod
    def _delete_existing_source_chunks(vectorstore: Chroma, source_name: str) -> None:
        """Rimuove eventuali chunk obsoleti della stessa sorgente prima del re-upload."""
        if not hasattr(vectorstore, "delete"):
            return
        try:
            vectorstore.delete(where={"source": source_name})
        except Exception as exc:
            logger.debug(
                "Could not delete stale chunks for source '%s': %s",
                source_name,
                exc,
            )

    def get_vectorstore(self) -> Chroma:
        """Carica o inizializza il VectorStore di Chroma in modo thread-safe."""
        with self._lock:
            if self._vectorstore is not None:
                return self._vectorstore

            try:
                vectorstore = Chroma(
                    persist_directory=self.persist_dir,
                    embedding_function=self.embeddings,
                    collection_metadata={"hnsw:space": "cosine"},
                )
            except TypeError:
                vectorstore = Chroma(
                    persist_directory=self.persist_dir,
                    embedding_function=self.embeddings,
                )
            self._vectorstore = vectorstore

            if (
                self._is_collection_empty(vectorstore)
                and os.path.exists(self.core_kb_dir)
                and os.listdir(self.core_kb_dir)
            ):
                docs = self._load_core_kb_documents()
                if docs:
                    try:
                        splits = self._split_documents_with_indices(docs)
                        self._add_splits_idempotent(vectorstore, splits)
                    except Exception as exc:
                        logger.error(
                            "Failed to index initial knowledge base from '%s': %s",
                            self.core_kb_dir,
                            exc,
                        )

            return self._vectorstore

    def add_documents_from_texts(
        self,
        text_sources: List[Dict[str, str]],
    ) -> int:
        """
        Aggiunge al vectorstore una lista di testi forniti come dizionari.
        Formato di ciascun elemento: {"content": str, "source_name": str}
        Rende la funzione del tutto generica rispetto alla sorgente (file caricati via API, CLI o UI).
        """
        if not text_sources:
            return 0

        new_docs: List[Document] = []
        sources_to_clean: Set[str] = set()
        for src in text_sources:
            content = src.get("content", "")
            source_name = src.get("source_name", "unknown")
            if content:
                doc = Document(
                    page_content=content,
                    metadata={"source": source_name},
                )
                new_docs.append(doc)
                sources_to_clean.add(source_name)

        if not new_docs:
            return 0

        with self._lock:
            try:
                vectorstore = self.get_vectorstore()
                for source_name in sources_to_clean:
                    self._delete_existing_source_chunks(vectorstore, source_name)
                splits = self._split_documents_with_indices(new_docs)
                return self._add_splits_idempotent(vectorstore, splits)
            except Exception as exc:
                logger.error("Failed to add documents to vectorstore: %s", exc)
                return 0

    @staticmethod
    def save_source_documents(
        rag_docs_dir: str,
        text_sources: List[Dict[str, str]],
    ) -> int:
        """Persist source documents safely inside rag_docs_dir."""
        return save_text_documents_confined(
            target_dir=rag_docs_dir,
            text_sources=text_sources,
        )

    def add_and_persist_documents(
        self,
        text_sources: List[Dict[str, str]],
    ) -> int:
        """Index text sources into the vectorstore and persist them only when indexing succeeds."""
        added = self.add_documents_from_texts(text_sources)
        if added > 0 and self.core_kb_dir:
            self.save_source_documents(self.core_kb_dir, text_sources)
        return added

    def retrieve_context(
        self,
        query: str,
        k: int = 3,
        score_threshold: Optional[float] = None,
        include_sources: bool = True,
    ) -> str:
        """Esegue la ricerca di similarità sul vectorstore e formatta il testo estratto."""
        if not query or not query.strip():
            return "No additional context available."

        effective_threshold = (
            score_threshold if score_threshold is not None else self.score_threshold
        )

        with self._lock:
            try:
                vectorstore = self.get_vectorstore()
                retrieved_docs: Optional[List[Document]] = None

                if effective_threshold is not None and hasattr(
                    vectorstore, "similarity_search_with_relevance_scores"
                ):
                    scored_docs = vectorstore.similarity_search_with_relevance_scores(
                        query, k=k
                    )
                    if isinstance(scored_docs, list):
                        retrieved_docs = [
                            doc
                            for doc, score in scored_docs
                            if score >= effective_threshold
                        ]

                if retrieved_docs is None:
                    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
                    retrieved_docs = retriever.invoke(query)

                if not retrieved_docs:
                    return "No additional context available."

                formatted_chunks: List[str] = []
                for doc in retrieved_docs:
                    source = doc.metadata.get("source") if doc.metadata else None
                    if include_sources and source:
                        source_name = os.path.basename(str(source).strip())
                        if source_name:
                            formatted_chunks.append(
                                f"[Source: {source_name}]\n{doc.page_content}"
                            )
                        else:
                            formatted_chunks.append(doc.page_content)
                    else:
                        formatted_chunks.append(doc.page_content)

                return "\n".join(formatted_chunks)
            except Exception as exc:
                logger.error(
                    "Failed to retrieve context for query '%s': %s", query, exc
                )
                return "No additional context available."

    def list_sources(self) -> List[str]:
        """Restituisce l'elenco ordinato dei nomi file unici indicizzati nel vectorstore."""
        with self._lock:
            try:
                vectorstore = self.get_vectorstore()
                data = vectorstore.get(include=["metadatas"])

                metadatas = data.get("metadatas") if isinstance(data, dict) else None
                if not metadatas:
                    return []

                sources: Set[str] = set()
                for meta in metadatas:
                    if isinstance(meta, dict):
                        src = meta.get("source")
                        if src and str(src).strip():
                            basename = os.path.basename(str(src).strip())
                            if basename:
                                sources.add(basename)
                return sorted(sources)
            except Exception as exc:
                logger.error("Failed to list sources from vectorstore: %s", exc)
                return []

    def reset_vectorstore(self) -> None:
        """Resetta la collezione del vectorstore e azzera la cache dell'istanza."""
        with self._lock:
            target = self._vectorstore
            if target is None and os.path.exists(self.persist_dir):
                try:
                    target = Chroma(
                        persist_directory=self.persist_dir,
                        embedding_function=self.embeddings,
                    )
                except Exception as exc:
                    logger.error(
                        "Failed to open vectorstore for reset in '%s': %s",
                        self.persist_dir,
                        exc,
                    )
                    return

            if target is not None:
                try:
                    if hasattr(target, "reset_collection"):
                        target.reset_collection()
                    elif hasattr(target, "delete_collection"):
                        target.delete_collection()
                except Exception as exc:
                    logger.error("Failed to reset vectorstore collection: %s", exc)
                    try:
                        if hasattr(target, "delete_collection"):
                            target.delete_collection()
                    except Exception as fallback_exc:
                        logger.error(
                            "Fallback delete_collection also failed: %s", fallback_exc
                        )
                finally:
                    self._vectorstore = None
