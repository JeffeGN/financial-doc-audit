import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
import numpy as np
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field
from src.extraction.extractor import _is_daily_quota_error
from src.logger import get_logger
from src.rag.chunker import DocumentChunk

logger = get_logger("vector_store")

DEFAULT_EMBEDDING_ALIAS = "gemini-embedding-001"

EmbeddingTaskType = Literal[
    "RETRIEVAL_DOCUMENT",
    "RETRIEVAL_QUERY",
    "SEMANTIC_SIMILARITY",
    "CLASSIFICATION",
    "CLUSTERING",
]


class VectorStoreManifest(BaseModel):
    """Persistent metadata manifest paired with the L2-normalized NumPy embedding matrix."""

    embedding_model: str
    embedding_dimension: int = Field(ge=1)
    chunk_count: int = Field(ge=1)
    created_at_iso: str
    chunks: list[DocumentChunk]


class RetrievedChunk(BaseModel):
    """Search result pairing a semantic chunk with its cosine similarity score."""

    score: float = Field(ge=-1.0, le=1.0)
    chunk: DocumentChunk


def _score_embedding_model(model_name: str) -> tuple[int, int, tuple[int, ...]]:
    """Rank available embedding models by family preference, stability, and version number."""
    lowered = model_name.lower()
    is_gemini_embedding = 1 if "gemini-embedding" in lowered else 0
    is_stable = 0 if any(tag in lowered for tag in ("exp", "preview", "experimental")) else 1

    version_match = re.search(r"(\d+(?:\.\d+)*)", lowered)
    if version_match:
        version_tuple = tuple(int(part) for part in version_match.group(1).split("."))
    else:
        version_tuple = (0,)

    return (is_gemini_embedding, is_stable, version_tuple)


def discover_embedding_model(
    client: genai.Client,
    blocked_models: set[str] | None = None,
) -> str:
    """Query the Gemini API in real time to find an active model supporting embedContent."""
    normalized_blocked = {m.removeprefix("models/").lower() for m in (blocked_models or set())}
    candidates: list[str] = []

    for model_info in client.models.list():
        raw_name = getattr(model_info, "name", "") or ""
        clean_name = raw_name.removeprefix("models/")
        lowered = clean_name.lower()

        if lowered in normalized_blocked:
            continue

        supported_actions = getattr(model_info, "supported_actions", None) or []
        if "embedContent" not in supported_actions:
            continue

        candidates.append(clean_name)

    if not candidates:
        raise RuntimeError(
            "No active Gemini models supporting embedContent were found for this API key."
        )

    return max(candidates, key=_score_embedding_model)


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """Normalize each row vector in a 2D float32 array to unit L2 norm."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / safe_norms).astype(np.float32)


def embed_texts_batched(
    client: genai.Client,
    texts: list[str],
    model_name: str = DEFAULT_EMBEDDING_ALIAS,
    task_type: EmbeddingTaskType = "RETRIEVAL_DOCUMENT",
    batch_size: int = 50,
    max_retries: int = 3,
    base_retry_delay: float = 5.0,
    max_model_switches: int = 5,
) -> tuple[np.ndarray, str]:
    """Generate L2-normalized embeddings in batches with self-healing model discovery."""
    if not texts:
        raise ValueError("texts cannot be empty.")
    if not 1 <= batch_size <= 100:
        raise ValueError(f"batch_size must be between 1 and 100, got {batch_size}")
    if not 1 <= max_retries <= 10:
        raise ValueError(f"max_retries must be between 1 and 10, got {max_retries}")
    if not 0.5 <= base_retry_delay <= 60.0:
        raise ValueError(f"base_retry_delay must be between 0.5 and 60.0, got {base_retry_delay}")
    if not 1 <= max_model_switches <= 10:
        raise ValueError(
            f"max_model_switches must be between 1 and 10, got {max_model_switches}"
        )

    active_model = model_name.removeprefix("models/")
    blocked_models: set[str] = set()
    all_vectors: list[list[float]] = []
    use_task_type_config = True

    for start_idx in range(0, len(texts), batch_size):
        batch = texts[start_idx : start_idx + batch_size]
        attempt = 1
        model_switches = 0

        while attempt <= max_retries:
            try:
                config = (
                    types.EmbedContentConfig(task_type=task_type)
                    if use_task_type_config
                    else None
                )
                logger.debug(
                    f"[DEBUG] Embedding batch {start_idx // batch_size + 1} "
                    f"({len(batch)} item(s)) with '{active_model}'."
                )
                response = client.models.embed_content(
                    model=active_model,
                    contents=batch,
                    config=config,
                )

                embeddings_list = getattr(response, "embeddings", None) or []
                if len(embeddings_list) != len(batch):
                    raise RuntimeError(
                        f"Expected {len(batch)} embeddings, received {len(embeddings_list)}."
                    )

                for emb in embeddings_list:
                    values = getattr(emb, "values", None)
                    if not values:
                        raise RuntimeError("Received empty embedding vector from Gemini API.")
                    all_vectors.append(list(values))
                break

            except errors.APIError as api_err:
                if api_err.code == 400 and use_task_type_config and "task_type" in (
                    api_err.message or ""
                ).lower():
                    logger.warning(
                        f"[EXCEPT] Model '{active_model}' rejected task_type config; retrying without it."
                    )
                    use_task_type_config = False
                    continue

                daily_quota_hit = _is_daily_quota_error(api_err)
                if (api_err.code == 404 or daily_quota_hit) and model_switches < max_model_switches:
                    reason = "404 NOT_FOUND" if api_err.code == 404 else "429 DAILY QUOTA EXHAUSTED"
                    logger.warning(
                        f"[EXCEPT] Embedding model '{active_model}' unavailable ({reason}). "
                        "Discovering next embedding model..."
                    )
                    blocked_models.add(active_model)
                    active_model = discover_embedding_model(
                        client=client, blocked_models=blocked_models
                    )
                    model_switches += 1
                    attempt = 1
                    logger.info(
                        f"[UPDATE] Switched active embedding model to '{active_model}'."
                    )
                    continue

                is_retryable = api_err.code in (429, 500, 502, 503, 504)
                if is_retryable and attempt < max_retries:
                    wait_seconds = base_retry_delay * (2 ** (attempt - 1))
                    logger.warning(
                        f"[EXCEPT] Transient embedding error (code={api_err.code}). "
                        f"Retrying in {wait_seconds:.1f}s..."
                    )
                    time.sleep(wait_seconds)
                    attempt += 1
                    continue

                logger.error(
                    f"[EXCEPT] Gemini embedding API error (code={api_err.code}): {api_err.message}"
                )
                raise

    matrix = np.array(all_vectors, dtype=np.float32)
    return _l2_normalize(matrix), active_model


class LocalNumpyVectorStore:
    """Disk-backed cosine-similarity vector store built on NumPy and Pydantic."""

    def __init__(self, store_dir: Path) -> None:
        self.store_dir = store_dir
        self.embeddings_path = store_dir / "embeddings.npy"
        self.manifest_path = store_dir / "chunks_metadata.json"
        self.embeddings: np.ndarray | None = None
        self.manifest: VectorStoreManifest | None = None

    def exists(self) -> bool:
        """Check whether both the NumPy matrix and metadata manifest exist on disk."""
        return self.embeddings_path.exists() and self.manifest_path.exists()

    def build_and_save(
        self,
        client: genai.Client,
        chunks: list[DocumentChunk],
        embedding_model: str = DEFAULT_EMBEDDING_ALIAS,
        batch_size: int = 50,
    ) -> VectorStoreManifest:
        """Embed all chunks in batches and persist normalized vectors and metadata to disk."""
        if not chunks:
            raise ValueError("Cannot build vector store from an empty chunk list.")

        self.store_dir.mkdir(parents=True, exist_ok=True)
        texts = [c.text for c in chunks]

        normalized_matrix, resolved_model = embed_texts_batched(
            client=client,
            texts=texts,
            model_name=embedding_model,
            task_type="RETRIEVAL_DOCUMENT",
            batch_size=batch_size,
        )

        manifest = VectorStoreManifest(
            embedding_model=resolved_model,
            embedding_dimension=int(normalized_matrix.shape[1]),
            chunk_count=len(chunks),
            created_at_iso=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            chunks=chunks,
        )

        np.save(self.embeddings_path, normalized_matrix)
        self.manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

        self.embeddings = normalized_matrix
        self.manifest = manifest

        logger.info(
            f"[ADD] Saved vector index to {self.store_dir} "
            f"(chunks={manifest.chunk_count}, dim={manifest.embedding_dimension}, model={resolved_model})."
        )
        return manifest

    def load(self) -> VectorStoreManifest:
        """Load the persisted NumPy embedding matrix and Pydantic manifest from disk."""
        if not self.exists():
            raise FileNotFoundError(
                f"Vector store files not found in {self.store_dir}. Build the index first."
            )

        self.embeddings = np.load(self.embeddings_path, allow_pickle=False)
        self.manifest = VectorStoreManifest.model_validate_json(
            self.manifest_path.read_text(encoding="utf-8")
        )
        return self.manifest

    def search(
        self,
        client: genai.Client,
        query: str,
        top_k: int = 6,
        min_score: float = 0.20,
        audit_status: Literal["PASS", "FAIL"] | None = None,
        doc_type: Literal["service_invoice", "bank_statement", "scanned_receipt"] | None = None,
        doc_id: str | None = None,
    ) -> list[RetrievedChunk]:
        """Search the vector store using cosine similarity and optional metadata filters."""
        if not query.strip():
            raise ValueError("query cannot be empty.")
        if not 1 <= top_k <= 50:
            raise ValueError(f"top_k must be between 1 and 50, got {top_k}")
        if not -1.0 <= min_score <= 1.0:
            raise ValueError(f"min_score must be between -1.0 and 1.0, got {min_score}")

        if self.embeddings is None or self.manifest is None:
            self.load()

        assert self.embeddings is not None
        assert self.manifest is not None

        query_matrix, _ = embed_texts_batched(
            client=client,
            texts=[query],
            model_name=self.manifest.embedding_model,
            task_type="RETRIEVAL_QUERY",
            batch_size=1,
        )
        query_vec = query_matrix[0]

        scores = self.embeddings @ query_vec
        ranked_indices = np.argsort(scores)[::-1]

        results: list[RetrievedChunk] = []
        for idx in ranked_indices:
            score = float(scores[int(idx)])
            if score < min_score:
                break

            chunk = self.manifest.chunks[int(idx)]
            if audit_status is not None and chunk.audit_status != audit_status:
                continue
            if doc_type is not None and chunk.doc_type != doc_type:
                continue
            if doc_id is not None and chunk.doc_id != doc_id:
                continue

            results.append(RetrievedChunk(score=round(score, 4), chunk=chunk))
            if len(results) >= top_k:
                break

        return results