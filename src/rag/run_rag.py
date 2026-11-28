import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from src.extraction.extractor import DEFAULT_MODEL_ALIAS
from src.logger import get_logger
from src.rag.chunker import build_corpus_chunks
from src.rag.qa_engine import answer_financial_question
from src.rag.vector_store import DEFAULT_EMBEDDING_ALIAS, LocalNumpyVectorStore

logger = get_logger("rag_runner")


def run_rag_pipeline(
    force_rebuild: bool = False,
    batch_size: int = 50,
    top_k: int = 6,
    min_score: float = 0.20,
    temperature: float = 0.0,
) -> None:
    """Build or load the persistent vector store and run an end-to-end grounded RAG check."""
    if not 1 <= batch_size <= 100:
        raise ValueError(f"batch_size must be between 1 and 100, got {batch_size}")
    if not 1 <= top_k <= 50:
        raise ValueError(f"top_k must be between 1 and 50, got {top_k}")
    if not -1.0 <= min_score <= 1.0:
        raise ValueError(f"min_score must be between -1.0 and 1.0, got {min_score}")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}")

    load_dotenv(override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "paste_your_api_key_here":
        raise EnvironmentError(
            "GEMINI_API_KEY is missing or still set to placeholder in .env file."
        )

    generative_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL_ALIAS).strip() or DEFAULT_MODEL_ALIAS
    embedding_model = (
        os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_ALIAS).strip()
        or DEFAULT_EMBEDDING_ALIAS
    )

    base_dir = Path(__file__).resolve().parents[2]
    extracted_dir = base_dir / "data" / "extracted"
    audit_reports_dir = base_dir / "data" / "audit_reports"
    store_dir = base_dir / "data" / "vector_store"

    client = genai.Client(api_key=api_key)
    vector_store = LocalNumpyVectorStore(store_dir=store_dir)

    if vector_store.exists() and not force_rebuild:
        manifest = vector_store.load()
        logger.info(
            f"[INFO] Checkpoint active: loaded existing vector store from {store_dir} "
            f"(chunks={manifest.chunk_count}, dim={manifest.embedding_dimension}, "
            f"model={manifest.embedding_model})."
        )
    else:
        logger.info("[INFO] Building semantic chunks and generating embeddings in batches...")
        chunks = build_corpus_chunks(
            extracted_dir=extracted_dir,
            audit_reports_dir=audit_reports_dir,
            include_audit_findings=True,
        )
        vector_store.build_and_save(
            client=client,
            chunks=chunks,
            embedding_model=embedding_model,
            batch_size=batch_size,
        )

    sample_question = (
        "Quais documentos reprovaram na auditoria matemática ou fiscal, "
        "quais são os valores divergentes e em quais páginas cada erro aparece?"
    )
    logger.info(f"[INFO] Running verification RAG query: '{sample_question}'")

    rag_result = answer_financial_question(
        client=client,
        vector_store=vector_store,
        question=sample_question,
        model_name=generative_model,
        top_k=top_k,
        min_score=min_score,
        audit_status="FAIL",
        temperature=temperature,
    )

    citations_summary = [
        f"{c.source_filename} (p.{c.page_number})" for c in rag_result.citations
    ]
    logger.info(
        f"[SUCCESS] RAG pipeline verified (gen_model={rag_result.generative_model_used}, "
        f"emb_model={rag_result.embedding_model_used}, chunks_used={rag_result.retrieved_chunks_count})."
    )
    logger.info(f"[INFO] Citations: {citations_summary}")
    logger.info(f"[INFO] Answer:\n{rag_result.answer}")


if __name__ == "__main__":
    run_rag_pipeline()