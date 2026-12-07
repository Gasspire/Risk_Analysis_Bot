from concurrent.futures import ThreadPoolExecutor
import time
from unittest.mock import MagicMock, patch
import numpy as np
import pytest
from models import (
    AssetExtractionOutput,
    ClusterAssetEvaluation,
    AssetDescriptionsOutput,
    ExtractedAssetRecord,
)
from core.asset_extraction import AssetDeduplicator, SystemDocumentStore
from core.asset_extractor import AssetExtractor, SemanticCluster


@patch("core.asset_extractor.OllamaEmbeddings")
def _make_extractor(tmp_path, mock_emb_cls):
    mock_emb = MagicMock()
    mock_emb_cls.return_value = mock_emb
    mock_factory = MagicMock()
    extractor = AssetExtractor(
        chain_factory=mock_factory, docs_dir=str(tmp_path / "docs")
    )
    return extractor, mock_emb, mock_factory


def test_document_management_and_text_loading(tmp_path):
    extractor, _, _ = _make_extractor(tmp_path)

    assert extractor.save_uploaded_documents([]) == 0
    saved = extractor.save_uploaded_documents(
        [
            {"content": "Billing database cluster.", "source_name": "arch.txt"},
            {"content": "Telemetry sensor node.", "source_name": "nodes"},
            {"content": "   ", "source_name": "empty.txt"},
        ]
    )
    assert saved == 2
    assert extractor.list_documents() == ["arch.txt", "nodes.txt"]

    combined = extractor.load_documents_text(extra_text="Synthetic platform context")
    assert "Synthetic platform context" in combined
    assert "Billing database cluster." in combined
    assert "Telemetry sensor node." in combined


def test_get_nlp_missing_model_raises(tmp_path):
    extractor, _, _ = _make_extractor(tmp_path)
    extractor.spacy_model = "nonexistent_spacy_model_xyz"
    with pytest.raises(RuntimeError, match="non trovato"):
        extractor._get_nlp()


def test_extract_candidate_nouns_spacy(tmp_path):
    extractor, _, _ = _make_extractor(tmp_path)

    assert extractor.extract_candidate_nouns("") == []

    text = (
        "The API gateway hosts user data and billing records. "
        "The telemetry node (VPN / DNS) connects to the core router - firewall."
    )
    candidates = extractor.extract_candidate_nouns(text)
    assert "api" in candidates
    assert "data" in candidates
    assert "telemetry node" in candidates
    assert "vpn" in candidates
    assert "dns" in candidates
    assert "hosts" not in candidates

    no_chunks = extractor.extract_candidate_nouns(text, include_noun_chunks=False)
    assert "data" in no_chunks


def test_compute_embeddings_and_clustering(tmp_path):
    extractor, mock_emb, _ = _make_extractor(tmp_path)

    empty_res = extractor.compute_embeddings([])
    assert empty_res.size == 0

    mock_emb.embed_documents.side_effect = [
        [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]],
        [[0.0, 1.0, 0.0]],
    ]
    embs = extractor.compute_embeddings(["a", "b", "c"], batch_size=2)
    assert embs.shape == (3, 3)
    np.testing.assert_allclose(np.linalg.norm(embs, axis=1), np.ones(3), atol=1e-5)

    assert extractor.cluster_kmeans_optimal([], np.empty((0, 0))) == ([], 0.0)
    small_clusters, sil = extractor.cluster_kmeans_optimal(["server", "db"], embs[:2])
    assert len(small_clusters) == 1
    assert sil == 1.0

    vec_cluster = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.98, 0.05, 0.0],
            [0.0, 1.0, 0.0],
            [0.05, 0.98, 0.0],
            [0.0, 0.0, 1.0],
            [0.05, 0.0, 0.98],
        ],
        dtype=np.float32,
    )
    terms = ["gateway", "proxy", "firewall", "router", "broker", "queue"]
    clusters, score = extractor.cluster_kmeans_optimal(
        terms, vec_cluster, k_min=2, k_max=4, silhouette_threshold=None
    )
    assert len(clusters) >= 2
    assert score > 0.5


def test_cohesion_filtering_and_merging(tmp_path):
    extractor, _, _ = _make_extractor(tmp_path)

    assert extractor.filter_clusters_by_cohesion([]) == []
    assert extractor._compute_internal_cohesion(np.array([[1.0, 0.0]])) == 0.0

    c1 = SemanticCluster(
        cluster_id=0,
        terms=["gateway", "proxy"],
        embeddings=np.array([[1.0, 0.0], [0.99, 0.1]], dtype=np.float32),
        centroid=np.array([1.0, 0.0], dtype=np.float32),
    )
    c_single = SemanticCluster(
        cluster_id=1,
        terms=["cdn"],
        embeddings=np.array([[0.98, 0.05]], dtype=np.float32),
        centroid=np.array([0.98, 0.05], dtype=np.float32),
    )
    c_low = SemanticCluster(
        cluster_id=2,
        terms=["desk", "cloud"],
        embeddings=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
        centroid=np.array([0.707, 0.707], dtype=np.float32),
    )

    filtered = extractor.filter_clusters_by_cohesion(
        [c1, c_single, c_low], min_cohesion=0.6
    )
    assert len(filtered) == 1
    assert "cdn" in filtered[0].terms

    assert extractor.merge_similar_clusters([filtered[0]]) == [filtered[0]]
    c_dup = SemanticCluster(
        cluster_id=1,
        terms=["edge router"],
        embeddings=np.array([[0.99, 0.02]], dtype=np.float32),
        centroid=np.array([0.99, 0.02], dtype=np.float32),
    )
    merged = extractor.merge_similar_clusters(
        [filtered[0], c_dup], max_centroid_similarity=0.8
    )
    assert len(merged) == 1
    assert "edge router" in merged[0].terms


def test_select_dedup_snippets_descriptions_and_pipeline(tmp_path):
    extractor, mock_emb, mock_factory = _make_extractor(tmp_path)

    assert extractor.select_asset_clusters_with_llm([]) == ([], [])

    ext_chain = MagicMock()
    ext_chain.invoke.return_value = AssetExtractionOutput(
        clusters_evaluation=[
            ClusterAssetEvaluation(
                cluster_id=0,
                contains_protectable_assets=True,
                extracted_assets=["Auth Gateway", "Auth gateways", "Firewall"],
            ),
            ClusterAssetEvaluation(
                cluster_id=1,
                contains_protectable_assets=False,
                extracted_assets=[],
            ),
        ]
    )
    mock_factory.get_asset_extraction_chain.return_value = ext_chain

    sample_clusters = [
        SemanticCluster(
            cluster_id=0,
            terms=["auth", "gateway", "firewall"],
            embeddings=np.eye(3, dtype=np.float32),
            centroid=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        )
    ]
    raw_assets, evals = extractor.select_asset_clusters_with_llm(
        sample_clusters, "Synthetic Platform"
    )
    assert len(evals) == 1
    assert "Auth Gateway" in raw_assets

    assert extractor.deduplicate_assets([]) == []
    mock_emb.embed_documents.return_value = [
        [1.0, 0.0],
        [0.0, 1.0],
    ]
    deduped = extractor.deduplicate_assets(
        ["Auth Gateway", "Auth gateways", "Firewall"]
    )
    assert deduped == ["Auth Gateway", "Firewall"]

    assert (
        extractor._extract_relevant_snippets("", ["Firewall"])
        == "No document text provided."
    )
    snippets = extractor._extract_relevant_snippets(
        "Unrelated line.\nThe Firewall protects the Auth Gateway.", ["Firewall"]
    )
    assert "Firewall protects" in snippets
    fallback_snip = extractor._extract_relevant_snippets("Alpha beta gamma.", ["Zeta"])
    assert "Alpha beta gamma." in fallback_snip

    assert extractor.generate_asset_descriptions([], "text") == []
    desc_chain = MagicMock()
    desc_chain.invoke.return_value = AssetDescriptionsOutput(
        assets=[
            ExtractedAssetRecord(name="Auth Gateway", description="Handles user login.")
        ]
    )
    mock_factory.get_asset_description_chain.return_value = desc_chain

    described = extractor.generate_asset_descriptions(
        ["Auth Gateway", "Firewall"],
        "The Auth Gateway and Firewall.",
        "Synthetic Platform",
    )
    assert described[0].description == "Handles user login."
    assert "system architecture documentation" in described[1].description

    empty_res = extractor.extract_assets_pipeline(extra_text="")
    assert empty_res.candidate_terms_count == 0

    mock_emb.embed_documents.side_effect = lambda batch: [
        [1.0 if i % 2 == 0 else 0.0, 0.0 if i % 2 == 0 else 1.0, 0.1 * i]
        for i in range(len(batch))
    ]
    pipe_res = extractor.extract_assets_pipeline(
        extra_text="The Auth Gateway validates tokens and the Firewall filters external traffic."
    )
    assert pipe_res.candidate_terms_count > 0
    assert len(pipe_res.described_assets) >= 1
    assert pipe_res.extraction_mode == "clustering"


def test_delete_document_and_path_security(tmp_path):
    extractor, _, _ = _make_extractor(tmp_path)

    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("sensitive external content", encoding="utf-8")

    extractor.save_uploaded_documents(
        [{"content": "Internal architecture notes.", "source_name": "internal.txt"}]
    )
    assert extractor.list_documents() == ["internal.txt"]

    assert extractor.delete_document("internal.txt") is True
    assert extractor.list_documents() == []
    assert extractor.delete_document("missing.txt") is False
    assert extractor.delete_document("") is False

    assert extractor.delete_document("../outside.txt") is False
    assert extractor.delete_document(str(outside_file)) is False
    assert outside_file.exists()

    store = SystemDocumentStore(str(tmp_path / "docs"))
    saved = store.save_uploaded_documents(
        [{"content": "Safe content", "source_name": "../../escaped_name.md"}]
    )
    assert saved == 1
    assert store.list_documents() == ["escaped_name.md"]
    assert not (tmp_path / "escaped_name.md").exists()


def test_contextual_mode_end_to_end_italian(tmp_path):
    extractor, mock_emb, mock_factory = _make_extractor(tmp_path)

    mock_llm = MagicMock()
    mock_structured = MagicMock()
    mock_structured.return_value = AssetDescriptionsOutput(
        assets=[
            ExtractedAssetRecord(
                name="server PACS",
                description="Descrizione non disponibile.",
            ),
            ExtractedAssetRecord(
                name="Server PACS",
                description="Server clinico che archivia e gestisce le immagini diagnostiche.",
            ),
            ExtractedAssetRecord(
                name="firewall perimetrale",
                description="Apparato di sicurezza che protegge la rete clinica dall'esterno.",
            ),
            ExtractedAssetRecord(
                name="Perimetral Firewall",
                description="Breve.",
            ),
        ]
    )
    mock_llm.with_structured_output.return_value = mock_structured
    mock_factory.get_llm.return_value = mock_llm

    # 3 nomi unici dopo deduplicazione lessicale: "server PACS", "firewall perimetrale", "Perimetral Firewall"
    # "firewall perimetrale" e "Perimetral Firewall" sono semanticamente duplicati (sim >= 0.86)
    mock_emb.embed_documents.return_value = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.02, 0.99, 0.0],
    ]

    italian_text = (
        "Il server PACS archivia le immagini diagnostiche dietro il firewall perimetrale "
        "nella VLAN clinica dedicata."
    )
    res = extractor.extract_assets_pipeline(
        extra_text=italian_text,
        general_context="Infrastruttura ospedaliera",
        mode="contextual",
    )

    assert res.extraction_mode == "contextual"
    assert res.candidate_terms_count == 4
    assert res.clusters_after_merge == 1
    assert res.final_assets == ["server PACS", "firewall perimetrale"]
    assert len(res.described_assets) == 2
    assert (
        res.described_assets[0].description
        == "Server clinico che archivia e gestisce le immagini diagnostiche."
    )
    assert (
        res.described_assets[1].description
        == "Apparato di sicurezza che protegge la rete clinica dall'esterno."
    )


def test_contextual_mode_empty_text_and_llm_error_resilience(tmp_path):
    extractor, _, mock_factory = _make_extractor(tmp_path)

    empty_res = extractor.extract_assets_pipeline(extra_text="   ", mode="contextual")
    assert empty_res.extraction_mode == "contextual"
    assert empty_res.final_assets == []

    mock_llm = MagicMock()
    mock_structured = MagicMock(side_effect=RuntimeError("Ollama timeout"))
    mock_llm.with_structured_output.return_value = mock_structured
    mock_factory.get_llm.return_value = mock_llm

    err_res = extractor.extract_assets_pipeline(
        extra_text="Il server PACS gestisce i referti.", mode="contextual"
    )
    assert err_res.extraction_mode == "contextual"
    assert err_res.final_assets == []
    assert err_res.clusters_after_merge == 1


def test_extract_assets_pipeline_invalid_mode_raises(tmp_path):
    extractor, _, _ = _make_extractor(tmp_path)
    with pytest.raises(ValueError, match="unknown_mode"):
        extractor.extract_assets_pipeline(extra_text="test", mode="unknown_mode")


def test_asset_deduplicator_fallback_without_spacy_and_semantic_records():
    def _fake_embeddings(terms):
        mapping = {
            "API Gateways": [1.0, 0.0],
            "Firewall Perimetrale": [0.0, 1.0],
            "Perimeter Firewall": [0.01, 0.999],
        }
        return np.asarray([mapping[t] for t in terms], dtype=np.float32)

    def _failing_nlp():
        raise RuntimeError("spaCy non disponibile")

    dedup = AssetDeduplicator(
        compute_embeddings_fn=_fake_embeddings,
        nlp_loader=_failing_nlp,
    )

    # Deduplicazione nomi con fallback leggero (senza spaCy): "API Gateways" == "api gateway"
    deduped_names = dedup.deduplicate_names(
        ["API Gateways", "api gateway!", "Firewall Perimetrale", "Perimeter Firewall"],
        semantic_threshold=0.90,
        use_spacy=True,
    )
    assert deduped_names == ["API Gateways", "Firewall Perimetrale"]

    # Deduplicazione record preservando la descrizione migliore sia su duplicato lessicale che semantico
    records = [
        ExtractedAssetRecord(
            name="API Gateways", description="Descrizione non disponibile."
        ),
        ExtractedAssetRecord(
            name="api gateway",
            description="Espone le API REST pubbliche con autenticazione OAuth2.",
        ),
        ExtractedAssetRecord(
            name="Firewall Perimetrale", description="Breve descrizione."
        ),
        ExtractedAssetRecord(
            name="Perimeter Firewall",
            description="Apparato di sicurezza che filtra tutto il traffico nord-sud verso la DMZ.",
        ),
    ]
    deduped_records = dedup.deduplicate_records(
        records, semantic_threshold=0.90, use_spacy=False
    )
    assert len(deduped_records) == 2
    assert deduped_records[0].name == "API Gateways"
    assert (
        deduped_records[0].description
        == "Espone le API REST pubbliche con autenticazione OAuth2."
    )
    assert deduped_records[1].name == "Firewall Perimetrale"
    assert (
        deduped_records[1].description
        == "Apparato di sicurezza che filtra tutto il traffico nord-sud verso la DMZ."
    )


def test_workspace_isolation_and_cp1252_decoding(tmp_path):
    base_docs = tmp_path / "docs"
    store_a = SystemDocumentStore(str(base_docs), workspace_id="ws-alpha")
    store_b = SystemDocumentStore(str(base_docs), workspace_id="ws-beta")

    assert (
        store_a.save_uploaded_documents(
            [{"content": "Alpha server only.", "source_name": "alpha.txt"}]
        )
        == 1
    )
    assert (
        store_b.save_uploaded_documents(
            [{"content": "Beta server only.", "source_name": "beta.txt"}]
        )
        == 1
    )

    assert store_a.list_documents() == ["alpha.txt"]
    assert store_b.list_documents() == ["beta.txt"]
    assert store_a.delete_document("beta.txt") is False
    assert store_b.list_documents() == ["beta.txt"]

    cp1252_path = base_docs / "ws-alpha" / "italian_cp1252.txt"
    cp1252_path.write_bytes("Gestione attività critiche.".encode("cp1252"))
    loaded_a = store_a.load_documents_text()
    assert "attività" in loaded_a
    assert "Beta server only." not in loaded_a

    with patch("core.asset_extractor.OllamaEmbeddings"):
        ext_a = AssetExtractor(
            chain_factory=MagicMock(),
            docs_dir=str(base_docs),
            workspace_id="ws-alpha",
        )
        assert "alpha.txt" in ext_a.list_documents()
        assert "beta.txt" not in ext_a.list_documents()


def test_extract_relevant_snippets_skips_oversized_first_paragraph():
    long_para = "firewall " + ("x" * 200)
    short_para = "firewall protects the core database."
    full_text = f"{long_para}\n\n{short_para}"

    snippets = AssetExtractor._extract_relevant_snippets(
        full_text=full_text, batch_assets=["firewall"], max_chars=80
    )
    assert snippets == short_para


def test_get_nlp_thread_safety(tmp_path):
    extractor, _, _ = _make_extractor(tmp_path)
    extractor.spacy_model = "test_shared_spacy_model"
    AssetExtractor._SHARED_NLP_CACHE.pop("test_shared_spacy_model", None)
    fake_nlp = MagicMock()
    load_calls = 0

    def _slow_spacy_load(_model_name):
        nonlocal load_calls
        time.sleep(0.02)
        load_calls += 1
        return fake_nlp

    try:
        with patch("core.asset_extractor.spacy.load", side_effect=_slow_spacy_load):
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda _: extractor._get_nlp(), range(8)))

        assert load_calls == 1
        assert all(res is fake_nlp for res in results)
    finally:
        AssetExtractor._SHARED_NLP_CACHE.pop("test_shared_spacy_model", None)


def test_contextual_strategy_uses_factory_chain_and_retries(tmp_path):
    from core.llm_chains import LLMChainFactory

    with patch("core.asset_extractor.OllamaEmbeddings") as mock_emb_cls:
        mock_emb = MagicMock()
        mock_emb.embed_documents.return_value = [[1.0, 0.0]]
        mock_emb_cls.return_value = mock_emb

        mock_factory = MagicMock(spec=LLMChainFactory)
        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = [
            RuntimeError("Transient error"),
            AssetDescriptionsOutput(
                assets=[
                    ExtractedAssetRecord(
                        name="Core Router",
                        description="Instrada il traffico di dorsale.",
                    )
                ]
            ),
        ]
        mock_factory.get_contextual_asset_extraction_chain.return_value = mock_chain

        extractor = AssetExtractor(
            chain_factory=mock_factory, docs_dir=str(tmp_path / "docs")
        )
        res = extractor.extract_assets_pipeline(
            extra_text="Il Core Router gestisce il traffico.", mode="contextual"
        )
        mock_factory.get_contextual_asset_extraction_chain.assert_called_once()
        assert mock_chain.invoke.call_count == 2
        assert res.final_assets == ["Core Router"]
