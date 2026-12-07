import threading
import time
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from core.rag_engine import RAGEngine


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_get_vectorstore_existing_and_cached(mock_emb, mock_chroma, tmp_path):
    persist_dir = tmp_path / "chroma"
    persist_dir.mkdir()
    (persist_dir / "chroma.sqlite3").write_text("dummy", encoding="utf-8")

    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(persist_dir=str(persist_dir), core_kb_dir=str(tmp_path / "kb"))
    vs1 = engine.get_vectorstore()
    vs2 = engine.get_vectorstore()

    assert vs1 is mock_vs
    assert vs2 is mock_vs
    mock_chroma.assert_called_once()


@patch("core.rag_engine.DirectoryLoader")
@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_get_vectorstore_initializes_from_core_kb(
    mock_emb, mock_chroma, mock_loader_cls, tmp_path
):
    persist_dir = tmp_path / "empty_chroma"
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "guideline.txt").write_text(
        "Synthetic security guideline.", encoding="utf-8"
    )

    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    mock_loader = MagicMock()
    mock_loader.load.return_value = [
        Document(page_content="Synthetic security guideline.")
    ]
    mock_loader_cls.return_value = mock_loader

    engine = RAGEngine(persist_dir=str(persist_dir), core_kb_dir=str(kb_dir))
    vs = engine.get_vectorstore()

    assert vs is mock_vs
    mock_vs.add_documents.assert_called_once()


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_add_documents_from_texts_and_retrieve_context(mock_emb, mock_chroma, tmp_path):
    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
    )

    assert engine.add_documents_from_texts([]) == 0
    assert (
        engine.add_documents_from_texts([{"content": "", "source_name": "a.txt"}]) == 0
    )

    count = engine.add_documents_from_texts(
        [{"content": "Policy rules for gateway.", "source_name": "policy.txt"}]
    )
    assert count >= 1
    mock_vs.add_documents.assert_called_once()

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="Chunk 1"),
        Document(page_content="Chunk 2"),
    ]
    mock_vs.as_retriever.return_value = mock_retriever
    assert engine.retrieve_context("gateway", k=2) == "Chunk 1\nChunk 2"

    mock_retriever.invoke.return_value = []
    assert engine.retrieve_context("unknown") == "No additional context available."


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_deterministic_sha256_ids_and_intra_batch_deduplication(
    mock_emb, mock_chroma, tmp_path
):
    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
    )

    # Intra-batch duplicate: two identical inputs should yield a single inserted chunk
    count_first = engine.add_documents_from_texts(
        [
            {"content": "Zero trust policy.", "source_name": "/docs/policy.txt"},
            {"content": "Zero trust policy.", "source_name": "policy.txt"},
            {"content": "Distinct rule.", "source_name": "policy.txt"},
        ]
    )
    assert count_first == 2
    first_call_kwargs = mock_vs.add_documents.call_args.kwargs
    first_docs = first_call_kwargs["documents"]
    first_ids = first_call_kwargs["ids"]
    assert len(first_docs) == 2
    assert len(first_ids) == 2
    assert len(set(first_ids)) == 2
    assert all(len(cid) == 64 for cid in first_ids)

    # Re-adding the same text must generate the exact same deterministic SHA-256 ID
    count_second = engine.add_documents_from_texts(
        [{"content": "Zero trust policy.", "source_name": "policy.txt"}]
    )
    assert count_second == 1
    second_ids = mock_vs.add_documents.call_args.kwargs["ids"]
    assert second_ids == [first_ids[0]]


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_compute_chunk_id_and_add_splits_edge_cases(mock_emb, mock_chroma, tmp_path):
    id_empty_source = RAGEngine._compute_chunk_id("", 0, "  hello  ")
    id_unknown = RAGEngine._compute_chunk_id("unknown", 0, "hello")
    id_slash_only = RAGEngine._compute_chunk_id("/", 0, "hello")
    assert id_empty_source == id_unknown == id_slash_only

    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs
    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
    )

    assert engine._add_splits_idempotent(mock_vs, []) == 0

    # Splits without pre-populated chunk_index use per-source counter
    splits = [
        Document(page_content="Chunk A", metadata={"source": "doc.txt"}),
        Document(page_content="Chunk B", metadata={"source": "doc.txt"}),
    ]
    added = engine._add_splits_idempotent(mock_vs, splits)
    assert added == 2
    ids = mock_vs.add_documents.call_args.kwargs["ids"]
    assert ids == [
        RAGEngine._compute_chunk_id("doc.txt", 0, "Chunk A"),
        RAGEngine._compute_chunk_id("doc.txt", 1, "Chunk B"),
    ]


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_get_vectorstore_loads_txt_and_md_utf8(mock_emb, mock_chroma, tmp_path):
    persist_dir = tmp_path / "empty_chroma"
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "policy.txt").write_text(
        "Regola di sicurezza: cifratura obbligatoria.", encoding="utf-8"
    )
    sub_dir = kb_dir / "nested"
    sub_dir.mkdir()
    (sub_dir / "architecture.md").write_text(
        "# Architettura\nFirewall perimetrale e WAF.", encoding="utf-8"
    )

    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(persist_dir=str(persist_dir), core_kb_dir=str(kb_dir))
    vs = engine.get_vectorstore()

    assert vs is mock_vs
    mock_vs.add_documents.assert_called_once()
    added_docs = mock_vs.add_documents.call_args.kwargs["documents"]
    added_ids = mock_vs.add_documents.call_args.kwargs["ids"]
    assert len(added_docs) == 2
    assert len(added_ids) == 2
    contents = " ".join(doc.page_content for doc in added_docs)
    assert "cifratura obbligatoria" in contents
    assert "Firewall perimetrale" in contents


@patch("core.rag_engine.DirectoryLoader")
@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_get_vectorstore_handles_loader_and_indexing_errors(
    mock_emb, mock_chroma, mock_loader_cls, tmp_path
):
    persist_dir = tmp_path / "empty_chroma"
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "broken.txt").write_text("data", encoding="utf-8")

    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    # Loader raises an error -> vectorstore is still created and returned
    mock_loader_cls.side_effect = RuntimeError("Disk read error")
    engine = RAGEngine(persist_dir=str(persist_dir), core_kb_dir=str(kb_dir))
    assert engine.get_vectorstore() is mock_vs

    # Indexing raises an error -> vectorstore is still created and returned
    mock_loader_cls.side_effect = None
    mock_loader = MagicMock()
    mock_loader.load.return_value = [
        Document(page_content="Some text", metadata={"source": "a.txt"})
    ]
    mock_loader_cls.return_value = mock_loader
    mock_vs.add_documents.side_effect = RuntimeError("Embedding failure")

    engine2 = RAGEngine(persist_dir=str(persist_dir), core_kb_dir=str(kb_dir))
    assert engine2.get_vectorstore() is mock_vs


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_retrieve_context_source_formatting(mock_emb, mock_chroma, tmp_path):
    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="Rule 1", metadata={"source": "/kb/nist_glossary.txt"}),
        Document(page_content="Rule 2", metadata={}),
    ]
    mock_vs.as_retriever.return_value = mock_retriever

    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
    )

    with_sources = engine.retrieve_context("nist", include_sources=True)
    assert with_sources == "[Source: nist_glossary.txt]\nRule 1\nRule 2"

    without_sources = engine.retrieve_context("nist", include_sources=False)
    assert without_sources == "Rule 1\nRule 2"


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_retrieve_context_score_threshold_and_fallback(mock_emb, mock_chroma, tmp_path):
    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    doc_high = Document(
        page_content="High relevance rule",
        metadata={"source": "/kb/security.md"},
    )
    doc_low = Document(
        page_content="Irrelevant noise",
        metadata={"source": "/kb/other.txt"},
    )
    mock_vs.similarity_search_with_relevance_scores.return_value = [
        (doc_high, 0.82),
        (doc_low, 0.15),
    ]

    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
        score_threshold=0.4,
    )

    result = engine.retrieve_context("security", k=2)
    assert result == "[Source: security.md]\nHigh relevance rule"
    mock_vs.similarity_search_with_relevance_scores.assert_called_with("security", k=2)

    # All below per-call threshold -> No additional context available.
    assert (
        engine.retrieve_context("security", k=2, score_threshold=0.95)
        == "No additional context available."
    )

    # Fallback to as_retriever when similarity_search_with_relevance_scores returns MagicMock
    mock_vs_legacy = MagicMock()
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [Document(page_content="Legacy chunk")]
    mock_vs_legacy.as_retriever.return_value = mock_retriever
    mock_chroma.return_value = mock_vs_legacy

    engine_legacy = RAGEngine(
        persist_dir=str(tmp_path / "chroma2"),
        core_kb_dir=str(tmp_path / "missing_kb"),
        score_threshold=0.4,
    )
    assert engine_legacy.retrieve_context("legacy") == "Legacy chunk"


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_retrieve_context_empty_query_and_exception_resilience(
    mock_emb, mock_chroma, tmp_path
):
    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
    )

    # Empty / whitespace queries return fallback without calling vectorstore
    assert engine.retrieve_context("") == "No additional context available."
    assert engine.retrieve_context("   \n\t ") == "No additional context available."
    mock_chroma.assert_not_called()

    # Retriever raises RuntimeError -> graceful fallback
    mock_retriever = MagicMock()
    mock_retriever.invoke.side_effect = RuntimeError("Ollama unreachable")
    mock_vs.as_retriever.return_value = mock_retriever
    assert engine.retrieve_context("firewall") == "No additional context available."

    # add_documents_from_texts raises RuntimeError -> returns 0
    mock_vs.add_documents.side_effect = RuntimeError("Ollama unreachable")
    assert (
        engine.add_documents_from_texts(
            [{"content": "Some policy", "source_name": "p.txt"}]
        )
        == 0
    )


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_list_sources_and_reset_vectorstore(mock_emb, mock_chroma, tmp_path):
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "metadatas": [
            {"source": "/kb/policy_b.txt"},
            {"source": "/kb/nested/policy_a.md"},
            {"source": "policy_b.txt"},
            {"source": ""},
            None,
        ]
    }
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
    )

    assert engine.list_sources() == ["policy_a.md", "policy_b.txt"]
    mock_vs.get.assert_called_once_with(include=["metadatas"])

    # Empty metadatas
    mock_vs.get.return_value = {"metadatas": []}
    assert engine.list_sources() == []

    # Exception during list_sources
    mock_vs.get.side_effect = RuntimeError("Chroma error")
    assert engine.list_sources() == []

    # reset_vectorstore calls reset_collection and clears cache
    assert engine._vectorstore is mock_vs
    engine.reset_vectorstore()
    mock_vs.reset_collection.assert_called_once()
    assert engine._vectorstore is None

    # Calling reset_vectorstore when already None is a safe no-op
    engine.reset_vectorstore()

    # Fallback to delete_collection if reset_collection raises
    mock_vs_fallback = MagicMock()
    mock_vs_fallback.reset_collection.side_effect = RuntimeError("Not supported")
    engine._vectorstore = mock_vs_fallback
    engine.reset_vectorstore()
    mock_vs_fallback.delete_collection.assert_called_once()
    assert engine._vectorstore is None

    # Fallback to delete_collection if reset_collection attribute is absent
    mock_vs_delete_only = MagicMock(spec=["delete_collection"])
    engine._vectorstore = mock_vs_delete_only
    engine.reset_vectorstore()
    mock_vs_delete_only.delete_collection.assert_called_once()
    assert engine._vectorstore is None


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_get_vectorstore_thread_safety_concurrent_calls(
    mock_emb, mock_chroma, tmp_path
):
    mock_vs = MagicMock()
    init_count = 0
    init_lock = threading.Lock()

    def slow_chroma(*args, **kwargs):
        nonlocal init_count
        time.sleep(0.05)
        with init_lock:
            init_count += 1
        return mock_vs

    mock_chroma.side_effect = slow_chroma

    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
    )

    num_threads = 6
    barrier = threading.Barrier(num_threads)
    results = []

    def worker():
        barrier.wait()
        results.append(engine.get_vectorstore())

    threads = [threading.Thread(target=worker) for _ in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert init_count == 1
    assert mock_chroma.call_count == 1
    assert len(results) == num_threads
    assert all(vs is mock_vs for vs in results)


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_get_vectorstore_loads_core_kb_when_collection_count_is_zero(
    mock_emb, mock_chroma, tmp_path
):
    persist_dir = tmp_path / "chroma_existing_empty"
    persist_dir.mkdir()
    (persist_dir / "chroma.sqlite3").write_text("dummy", encoding="utf-8")

    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "core_rule.txt").write_text("Core security baseline.", encoding="utf-8")

    mock_vs = MagicMock()
    mock_vs._collection.count.return_value = 0
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(persist_dir=str(persist_dir), core_kb_dir=str(kb_dir))
    vs = engine.get_vectorstore()

    assert vs is mock_vs
    mock_vs.add_documents.assert_called_once()
    added_docs = mock_vs.add_documents.call_args.kwargs["documents"]
    assert len(added_docs) == 1
    assert added_docs[0].metadata["scope"] == "core"
    assert added_docs[0].metadata["workspace_id"] == "__core__"


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_get_vectorstore_resilient_fallback_on_cp1252_and_corrupt_files(
    mock_emb, mock_chroma, tmp_path
):
    persist_dir = tmp_path / "empty_chroma"
    kb_dir = tmp_path / "kb"
    kb_dir.mkdir()
    (kb_dir / "cp1252_policy.txt").write_bytes("Regola €uro".encode("cp1252"))
    (kb_dir / "corrupt.txt").write_bytes(b"\x81\x8d\x8f\x90\x9d")
    (kb_dir / "valid.md").write_text("# Valid Markdown", encoding="utf-8")

    mock_vs = MagicMock()
    mock_vs._collection.count.return_value = 0
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(persist_dir=str(persist_dir), core_kb_dir=str(kb_dir))
    engine.get_vectorstore()

    mock_vs.add_documents.assert_called_once()
    added_docs = mock_vs.add_documents.call_args.kwargs["documents"]
    contents = " ".join(doc.page_content for doc in added_docs)
    assert "Regola €uro" in contents
    assert "Valid Markdown" in contents
    assert all(doc.metadata["scope"] == "core" for doc in added_docs)
    assert all(doc.metadata["workspace_id"] == "__core__" for doc in added_docs)


@patch("core.rag_engine.Chroma")
@patch("core.rag_engine.OllamaEmbeddings")
def test_workspace_isolation_ids_metadata_filters_and_stale_cleanup(
    mock_emb, mock_chroma, tmp_path
):
    mock_vs = MagicMock()
    mock_chroma.return_value = mock_vs

    engine = RAGEngine(
        persist_dir=str(tmp_path / "chroma"),
        core_kb_dir=str(tmp_path / "missing_kb"),
        score_threshold=0.5,
    )

    # 1. Distinct IDs and metadata across workspaces for the same filename & content
    count_ws1 = engine.add_documents_from_texts(
        [{"content": "Shared policy text.", "source_name": "policy.txt"}],
        workspace_id="ws-1",
    )
    assert count_ws1 == 1
    ws1_call = mock_vs.add_documents.call_args.kwargs
    ws1_ids = ws1_call["ids"]
    ws1_docs = ws1_call["documents"]
    assert ws1_docs[0].metadata["scope"] == "workspace"
    assert ws1_docs[0].metadata["workspace_id"] == "ws-1"

    count_ws2 = engine.add_documents_from_texts(
        [{"content": "Shared policy text.", "source_name": "policy.txt"}],
        workspace_id="ws-2",
    )
    assert count_ws2 == 1
    ws2_call = mock_vs.add_documents.call_args.kwargs
    ws2_ids = ws2_call["ids"]
    ws2_docs = ws2_call["documents"]
    assert ws2_docs[0].metadata["scope"] == "workspace"
    assert ws2_docs[0].metadata["workspace_id"] == "ws-2"
    assert ws1_ids != ws2_ids

    # 2. Re-uploading the same file in ws-1 deletes stale chunks before inserting
    mock_vs.delete.reset_mock()
    engine.add_documents_from_texts(
        [{"content": "Updated policy text.", "source_name": "policy.txt"}],
        workspace_id="ws-1",
    )
    mock_vs.delete.assert_called_once_with(
        where={"$and": [{"source": "policy.txt"}, {"workspace_id": "ws-1"}]}
    )

    # 3. retrieve_context passes workspace filter to similarity_search_with_relevance_scores
    expected_filter = {"$or": [{"workspace_id": "__core__"}, {"workspace_id": "ws-1"}]}
    mock_vs.similarity_search_with_relevance_scores.return_value = [
        (Document(page_content="WS1 chunk", metadata={"source": "policy.txt"}), 0.9)
    ]
    res = engine.retrieve_context("policy", k=2, workspace_id="ws-1")
    assert res == "[Source: policy.txt]\nWS1 chunk"
    mock_vs.similarity_search_with_relevance_scores.assert_called_with(
        "policy", k=2, filter=expected_filter
    )

    # 4. retrieve_context passes workspace filter to as_retriever when threshold is None
    mock_retriever = MagicMock()
    mock_retriever.invoke.return_value = [
        Document(page_content="Retriever chunk", metadata={"source": "policy.txt"})
    ]
    mock_vs.as_retriever.return_value = mock_retriever
    engine_no_thresh = RAGEngine(
        persist_dir=str(tmp_path / "chroma_no_thresh"),
        core_kb_dir=str(tmp_path / "missing_kb"),
        score_threshold=None,
    )
    res2 = engine_no_thresh.retrieve_context("policy", k=4, workspace_id="ws-1")
    assert res2 == "[Source: policy.txt]\nRetriever chunk"
    mock_vs.as_retriever.assert_called_with(
        search_kwargs={"k": 4, "filter": expected_filter}
    )

    # 5. list_sources passes workspace filter and falls back cleanly on TypeError
    mock_vs.get.reset_mock()
    mock_vs.get.return_value = {
        "metadatas": [
            {"source": "core.txt", "workspace_id": "__core__"},
            {"source": "ws1.txt", "workspace_id": "ws-1"},
        ]
    }
    assert engine.list_sources(workspace_id="ws-1") == ["core.txt", "ws1.txt"]
    mock_vs.get.assert_called_once_with(where=expected_filter, include=["metadatas"])

    # TypeError fallback in list_sources filters in Python
    def legacy_get(*args, **kwargs):
        if "where" in kwargs:
            raise TypeError("unexpected keyword argument 'where'")
        return {
            "metadatas": [
                {"source": "core.txt", "workspace_id": "__core__"},
                {"source": "ws1.txt", "workspace_id": "ws-1"},
                {"source": "ws2.txt", "workspace_id": "ws-2"},
            ]
        }

    mock_vs.get.side_effect = legacy_get
    assert engine.list_sources(workspace_id="ws-1") == ["core.txt", "ws1.txt"]
