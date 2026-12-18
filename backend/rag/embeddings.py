"""Hosted embedding provider abstraction, Jina AI client, and deterministic test fake."""

import hashlib
import math
from typing import Any, Protocol

from fastapi import status
import httpx

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger

logger = get_logger(__name__)

_JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"


class EmbeddingProvider(Protocol):
    """Provider-independent interface for generating document and query embeddings."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embedding vectors for document chunks."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding vector for a search query."""
        ...


def validate_embedding_vectors(
    vectors: Any,
    expected_count: int,
    expected_dimensions: int,
) -> list[list[float]]:
    """Validate embedding count, dimensions, numeric types, and finiteness."""
    if not isinstance(vectors, list) or len(vectors) != expected_count:
        raise AppException(
            message="Embedding provider returned an unexpected number of vectors.",
            status_code=status.HTTP_502_BAD_GATEWAY,
            code="invalid_embedding_response",
        )

    validated: list[list[float]] = []
    for vec in vectors:
        if not isinstance(vec, list) or len(vec) != expected_dimensions:
            raise AppException(
                message="Embedding vector dimension mismatch.",
                status_code=status.HTTP_502_BAD_GATEWAY,
                code="invalid_embedding_dimensions",
            )
        clean_vec: list[float] = []
        for value in vec:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise AppException(
                    message="Embedding vector contains non-numeric values.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    code="invalid_embedding_response",
                )
            float_val = float(value)
            if not math.isfinite(float_val):
                raise AppException(
                    message="Embedding vector contains non-finite values.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    code="invalid_embedding_response",
                )
            clean_vec.append(float_val)
        validated.append(clean_vec)

    return validated


class JinaEmbeddingProvider:
    """Hosted Jina AI embeddings provider using jina-embeddings-v3 over HTTPS."""

    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._transport = transport

    def _request_embeddings(self, texts: list[str], task: str) -> list[list[float]]:
        """Call Jina AI embeddings API and validate the returned vectors."""
        if not texts:
            return []
        if not self._settings.jina_api_key:
            raise AppException(
                message="Jina embedding API key is not configured.",
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                code="embedding_provider_unconfigured",
            )

        payload = {
            "model": self._settings.jina_embedding_model,
            "task": task,
            "dimensions": self._settings.embedding_dimensions,
            "normalized": True,
            "input": texts,
        }
        headers = {
            "Authorization": f"Bearer {self._settings.jina_api_key}",
            "Content-Type": "application/json",
        }

        try:
            with httpx.Client(
                timeout=self._settings.embedding_timeout_seconds,
                transport=self._transport,
            ) as client:
                response = client.post(
                    _JINA_EMBEDDINGS_URL,
                    json=payload,
                    headers=headers,
                )
        except httpx.TimeoutException as exc:
            logger.warning("Jina embedding request timed out (count=%d)", len(texts))
            raise AppException(
                message="Embedding provider request timed out.",
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                code="embedding_timeout",
            ) from exc
        except httpx.RequestError as exc:
            logger.warning(
                "Jina embedding request failed (%s)", type(exc).__name__
            )
            raise AppException(
                message="Embedding provider request failed.",
                status_code=status.HTTP_502_BAD_GATEWAY,
                code="embedding_provider_error",
            ) from exc

        if response.status_code in (401, 403):
            logger.warning(
                "Jina embedding authentication failed (status=%d)",
                response.status_code,
            )
            raise AppException(
                message="Embedding provider authentication failed.",
                status_code=status.HTTP_502_BAD_GATEWAY,
                code="embedding_auth_error",
            )
        if response.status_code == 429:
            logger.warning("Jina embedding rate limit exceeded")
            raise AppException(
                message="Embedding provider rate limit exceeded.",
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                code="embedding_rate_limited",
            )
        if response.status_code >= 400:
            logger.warning(
                "Jina embedding provider returned HTTP %d", response.status_code
            )
            raise AppException(
                message=f"Embedding provider returned HTTP {response.status_code}.",
                status_code=status.HTTP_502_BAD_GATEWAY,
                code="embedding_provider_error",
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise AppException(
                message="Embedding provider returned invalid JSON.",
                status_code=status.HTTP_502_BAD_GATEWAY,
                code="invalid_embedding_response",
            ) from exc

        data = body.get("data") if isinstance(body, dict) else None
        if not isinstance(data, list) or len(data) != len(texts):
            raise AppException(
                message="Embedding provider response count or 'data' structure is invalid.",
                status_code=status.HTTP_502_BAD_GATEWAY,
                code="invalid_embedding_response",
            )

        indexed_vectors: dict[int, Any] = {}
        for item in data:
            if not isinstance(item, dict):
                raise AppException(
                    message="Embedding provider returned malformed item structure.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    code="invalid_embedding_response",
                )
            idx = item.get("index")
            if isinstance(idx, bool) or not isinstance(idx, int):
                raise AppException(
                    message="Embedding provider response item is missing a valid integer index.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    code="invalid_embedding_response",
                )
            if idx < 0 or idx >= len(texts):
                raise AppException(
                    message="Embedding provider response index is out of range.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    code="invalid_embedding_response",
                )
            if idx in indexed_vectors:
                raise AppException(
                    message="Embedding provider response contains duplicate indices.",
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    code="invalid_embedding_response",
                )
            indexed_vectors[idx] = item.get("embedding")

        if set(indexed_vectors.keys()) != set(range(len(texts))):
            raise AppException(
                message="Embedding provider response indices do not cover expected range.",
                status_code=status.HTTP_502_BAD_GATEWAY,
                code="invalid_embedding_response",
            )

        raw_vectors = [indexed_vectors[i] for i in range(len(texts))]
        vectors = validate_embedding_vectors(
            raw_vectors,
            expected_count=len(texts),
            expected_dimensions=self._settings.embedding_dimensions,
        )

        logger.info(
            "Generated embeddings via Jina: count=%d dimensions=%d task=%s",
            len(vectors),
            self._settings.embedding_dimensions,
            task,
        )
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate passage embeddings for document chunks."""
        return self._request_embeddings(texts, task="retrieval.passage")

    def embed_query(self, text: str) -> list[float]:
        """Generate a query embedding for semantic search."""
        if not text or not text.strip():
            raise AppException(
                message="Query text cannot be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="empty_input",
            )
        return self._request_embeddings([text], task="retrieval.query")[0]


class FakeEmbeddingProvider:
    """Deterministic unit-normalized embedding provider for offline tests."""

    def __init__(self, dimensions: int = 1024) -> None:
        self._dimensions = dimensions

    def _embed_one(self, text: str) -> list[float]:
        """Generate a deterministic unit-normalized vector from text tokens."""
        vec = [0.0] * self._dimensions
        tokens = text.lower().split() or [text.lower()]
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self._dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate deterministic embeddings for document chunks."""
        return [self._embed_one(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        """Generate a deterministic embedding for a query string."""
        if not text or not text.strip():
            raise AppException(
                message="Query text cannot be empty.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="empty_input",
            )
        return self._embed_one(text)


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    """Return the configured hosted embedding provider."""
    resolved = settings or get_settings()
    if resolved.embedding_provider.lower() == "jina":
        return JinaEmbeddingProvider(settings=resolved)
    raise AppException(
        message=f"Unsupported embedding provider '{resolved.embedding_provider}'.",
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        code="unsupported_embedding_provider",
    )
