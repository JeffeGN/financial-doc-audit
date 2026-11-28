from fastapi.testclient import TestClient
import numpy as np
import pytest
from src.api.main import app, get_genai_client, get_vector_store
from src.rag.chunker import DocumentChunk
from src.rag.qa_engine import RagCitation, RagQueryResponse
from src.rag.vector_store import LocalNumpyVectorStore, VectorStoreManifest


@pytest.fixture()
def offline_client(tmp_path, monkeypatch) -> TestClient:
    """Provide a FastAPI TestClient backed by a temporary offline vector store and mocked LLM."""
    dummy_store = LocalNumpyVectorStore(store_dir=tmp_path)
    dummy_store.embeddings = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    dummy_store.manifest = VectorStoreManifest(
        embedding_model="gemini-embedding-001",
        embedding_dimension=3,
        chunk_count=1,
        created_at_iso="2026-11-28T00:00:00+00:00",
        chunks=[
            DocumentChunk(
                chunk_id="invoice_04_p1_audit_0",
                doc_id="invoice_04",
                source_filename="invoice_04.pdf",
                doc_type="service_invoice",
                audit_status="FAIL",
                page_number=1,
                section="audit_finding",
                text="Invoice total mismatch of +250.00 BRL on page 1.",
            )
        ],
    )

    def _mock_answer_financial_question(**kwargs) -> RagQueryResponse:
        return RagQueryResponse(
            question=kwargs["question"],
            answer="A nota invoice_04.pdf apresentou divergência de +R$ 250,00 na página 1.",
            citations=[
                RagCitation(
                    source_filename="invoice_04.pdf",
                    page_number=1,
                    audit_status="FAIL",
                    quote_snippet="Invoice total mismatch of +250.00 BRL on page 1.",
                )
            ],
            retrieved_chunks_count=1,
            generative_model_used="gemini-3.6-flash",
            embedding_model_used="gemini-embedding-001",
        )

    monkeypatch.setattr("src.api.main.answer_financial_question", _mock_answer_financial_question)
    app.dependency_overrides[get_vector_store] = lambda: dummy_store
    app.dependency_overrides[get_genai_client] = lambda: object()

    with TestClient(app) as client:
        yield client

    app.dependency_overrides.clear()


def test_health_endpoint(offline_client: TestClient) -> None:
    """Confirm /health responds with HTTP 200 and structured system status."""
    response = offline_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in ("ok", "degraded")
    assert body["audited_documents_count"] == 18


def test_audit_endpoints(offline_client: TestClient) -> None:
    """Confirm /audit/summary, filtered /audit/documents, and /audit/documents/{doc_id}."""
    summary_res = offline_client.get("/audit/summary")
    assert summary_res.status_code == 200
    summary = summary_res.json()
    assert summary["total_documents"] == 18
    assert summary["failed_documents"] == 4

    failed_res = offline_client.get("/audit/documents", params={"status": "FAIL"})
    assert failed_res.status_code == 200
    failed_docs = failed_res.json()
    assert len(failed_docs) == 4
    assert all(doc["status"] == "FAIL" for doc in failed_docs)

    doc_res = offline_client.get("/audit/documents/invoice_04")
    assert doc_res.status_code == 200
    assert doc_res.json()["doc_id"] == "invoice_04"

    missing_res = offline_client.get("/audit/documents/nonexistent_doc")
    assert missing_res.status_code == 404


def test_rag_query_endpoint_and_validation(offline_client: TestClient) -> None:
    """Confirm /rag/query returns page-cited answers and enforces parameter clamping."""
    valid_res = offline_client.post(
        "/rag/query",
        json={
            "question": "Qual nota fiscal teve divergência de R$ 250,00?",
            "top_k": 4,
            "audit_status": "FAIL",
        },
    )
    assert valid_res.status_code == 200
    data = valid_res.json()
    assert data["citations"][0]["source_filename"] == "invoice_04.pdf"
    assert data["citations"][0]["page_number"] == 1

    invalid_res = offline_client.post(
        "/rag/query",
        json={
            "question": "Ok",  # Below min_length=3
            "top_k": 500,      # Above max le=50
        },
    )
    assert invalid_res.status_code == 422