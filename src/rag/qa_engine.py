import time
from typing import Any, Literal
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field
from src.extraction.extractor import (
    DEFAULT_MODEL_ALIAS,
    _is_daily_quota_error,
    _is_timeout_exception,
    discover_next_available_model,
    get_preferred_extraction_model,
    set_cached_working_model,
)
from src.logger import get_logger
from src.rag.vector_store import LocalNumpyVectorStore, RetrievedChunk

logger = get_logger("rag_qa")

RAG_SYSTEM_PROMPT = (
    "You are a senior financial audit assistant answering questions strictly from retrieved, "
    "deterministically audited document chunks. "
    "Rules: "
    "1) Base your answer EXCLUSIVELY on the provided context blocks. Never invent numbers, dates, "
    "CNPJs, CPFs, or audit findings. "
    "2) If the provided context does not contain enough evidence to answer, state that clearly. "
    "3) Every factual claim must be backed by an entry in the 'citations' list containing the exact "
    "'source_filename', 1-based 'page_number', and supporting 'quote_snippet'. "
    "4) Respond in the same language as the user's question."
)


class RagCitation(BaseModel):
    """Page-level source citation grounding an answer claim."""

    source_filename: str = Field(description="Exact PDF filename cited (e.g., invoice_04.pdf).")
    page_number: int = Field(ge=1, description="1-based page number inside the cited PDF.")
    audit_status: Literal["PASS", "FAIL"] = Field(description="Audit status of the cited document.")
    quote_snippet: str = Field(description="Short factual excerpt supporting the statement.")


class RagStructuredPayload(BaseModel):
    """Structured LLM output schema enforcing grounded answers and citations."""

    answer: str = Field(description="Clear, well-structured answer grounded in the retrieved chunks.")
    citations: list[RagCitation] = Field(
        description="List of exact source files and page numbers supporting the answer."
    )


class RagQueryResponse(BaseModel):
    """Complete RAG response returned to callers and API endpoints."""

    question: str
    answer: str
    citations: list[RagCitation]
    retrieved_chunks_count: int = Field(ge=0)
    generative_model_used: str
    embedding_model_used: str


def _format_retrieved_context(retrieved: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into numbered evidence blocks with explicit page metadata."""
    blocks: list[str] = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        blocks.append(
            f"[EVIDENCE #{idx} | similarity={item.score:.4f} | "
            f"source_filename={c.source_filename} | page_number={c.page_number} | "
            f"audit_status={c.audit_status} | section={c.section}]\n{c.text}"
        )
    return "\n\n".join(blocks)


def answer_financial_question(
    client: genai.Client,
    vector_store: LocalNumpyVectorStore,
    question: str,
    model_name: str = DEFAULT_MODEL_ALIAS,
    top_k: int = 6,
    min_score: float = 0.20,
    audit_status: Literal["PASS", "FAIL"] | None = None,
    doc_type: Literal["service_invoice", "bank_statement", "scanned_receipt"] | None = None,
    doc_id: str | None = None,
    disable_thinking: bool = True,
    temperature: float = 0.0,
    max_retries: int = 3,
    base_retry_delay: float = 3.0,
    max_model_switches: int = 6,
) -> RagQueryResponse:
    """Retrieve relevant audited chunks and synthesize a page-cited answer using Gemini."""
    if not question.strip():
        raise ValueError("question cannot be empty.")
    if not 1 <= top_k <= 50:
        raise ValueError(f"top_k must be between 1 and 50, got {top_k}")
    if not -1.0 <= min_score <= 1.0:
        raise ValueError(f"min_score must be between -1.0 and 1.0, got {min_score}")
    if not 0.0 <= temperature <= 2.0:
        raise ValueError(f"temperature must be between 0.0 and 2.0, got {temperature}")
    if not 1 <= max_retries <= 10:
        raise ValueError(f"max_retries must be between 1 and 10, got {max_retries}")
    if not 0.5 <= base_retry_delay <= 60.0:
        raise ValueError(f"base_retry_delay must be between 0.5 and 60.0, got {base_retry_delay}")
    if not 1 <= max_model_switches <= 15:
        raise ValueError(
            f"max_model_switches must be between 1 and 15, got {max_model_switches}"
        )

    manifest = vector_store.manifest or vector_store.load()
    retrieved = vector_store.search(
        client=client,
        query=question,
        top_k=top_k,
        min_score=min_score,
        audit_status=audit_status,
        doc_type=doc_type,
        doc_id=doc_id,
    )

    if not retrieved:
        logger.warning("[EXCEPT] No document chunks met the retrieval threshold for the query.")
        return RagQueryResponse(
            question=question,
            answer=(
                "Não foram encontrados trechos nos documentos auditados que atendam aos filtros "
                "e ao limiar mínimo de similaridade para responder a esta pergunta."
            ),
            citations=[],
            retrieved_chunks_count=0,
            generative_model_used="none",
            embedding_model_used=manifest.embedding_model,
        )

    context_block = _format_retrieved_context(retrieved)
    user_prompt = (
        f"USER QUESTION:\n{question}\n\n"
        f"RETRIEVED AUDITED EVIDENCE:\n{context_block}"
    )

    active_model = get_preferred_extraction_model(model_name)
    blocked_models: set[str] = set()
    use_zero_thinking = disable_thinking
    attempt = 1
    model_switches = 0

    while attempt <= max_retries:
        try:
            config_kwargs: dict[str, Any] = {
                "system_instruction": RAG_SYSTEM_PROMPT,
                "temperature": temperature,
                "response_mime_type": "application/json",
                "response_schema": RagStructuredPayload,
            }
            if use_zero_thinking:
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            config = types.GenerateContentConfig(**config_kwargs)

            logger.debug(
                f"[DEBUG] Synthesizing RAG answer with '{active_model}' "
                f"from {len(retrieved)} retrieved chunk(s)."
            )
            response = client.models.generate_content(
                model=active_model,
                contents=[user_prompt],
                config=config,
            )

            parsed: RagStructuredPayload | None = None
            if response.parsed is not None and isinstance(response.parsed, RagStructuredPayload):
                parsed = response.parsed
            elif response.text:
                parsed = RagStructuredPayload.model_validate_json(response.text)

            if parsed is None:
                raise RuntimeError("Empty structured RAG response returned by Gemini.")

            set_cached_working_model(active_model)
            return RagQueryResponse(
                question=question,
                answer=parsed.answer,
                citations=parsed.citations,
                retrieved_chunks_count=len(retrieved),
                generative_model_used=active_model,
                embedding_model_used=manifest.embedding_model,
            )

        except errors.APIError as api_err:
            if (
                api_err.code == 400
                and use_zero_thinking
                and "thinking" in (api_err.message or "").lower()
            ):
                use_zero_thinking = False
                continue

            daily_quota_hit = _is_daily_quota_error(api_err)
            if (
                api_err.code in (404, 503, 504) or daily_quota_hit
            ) and model_switches < max_model_switches:
                reason = (
                    "429 DAILY QUOTA EXHAUSTED"
                    if daily_quota_hit
                    else f"HTTP {api_err.code}"
                )
                logger.warning(
                    f"[EXCEPT] Generative model '{active_model}' unavailable ({reason}). "
                    "Discovering next active model..."
                )
                blocked_models.add(active_model)
                active_model = discover_next_available_model(
                    client=client, blocked_models=blocked_models
                )
                model_switches += 1
                attempt = 1
                logger.info(
                    f"[UPDATE] Switched active RAG generative model to '{active_model}'."
                )
                continue

            is_retryable = api_err.code in (429, 500, 502, 503, 504)
            if is_retryable and attempt < max_retries:
                wait_seconds = base_retry_delay * (2 ** (attempt - 1))
                logger.warning(
                    f"[EXCEPT] Transient RAG API error (code={api_err.code}). "
                    f"Retrying in {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)
                attempt += 1
                continue

            logger.error(
                f"[EXCEPT] Gemini RAG generation error (code={api_err.code}): {api_err.message}"
            )
            raise

        except Exception as exc:
            if _is_timeout_exception(exc) and model_switches < max_model_switches:
                blocked_models.add(active_model)
                active_model = discover_next_available_model(
                    client=client, blocked_models=blocked_models
                )
                model_switches += 1
                attempt = 1
                logger.warning(
                    f"[EXCEPT] RAG request timed out; switched model to '{active_model}'."
                )
                continue
            logger.error(f"[EXCEPT] Unexpected RAG error: {exc}")
            raise

    raise RuntimeError(f"Exhausted {max_retries} attempts for RAG answer synthesis.")