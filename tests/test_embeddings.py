"""Tests for hosted Jina embedding provider, validation, errors, and fake embedder."""

import json
import math

import httpx
import pytest

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.rag.embeddings import (
    FakeEmbeddingProvider,
    JinaEmbeddingProvider,
    validate_embedding_vectors,
)


def _jina_settings(**overrides: object) -> Settings:
    """Build isolated Settings with a fake Jina API key."""
    defaults: dict[str, object] = {
        "_env_file": None,
        "jina_api_key": "jina_test_secret_key_do_not_log",
        "jina_embedding_model": "jina-embeddings-v3",
        "embedding_dimensions": 8,
        "embedding_timeout_seconds": 5.0,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_jina_provider_payload_and_response(capsys: pytest.CaptureFixture[str]) -> None:
    """JinaEmbeddingProvider sends expected task/model/dimensions and never logs secrets."""
    captured_requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url == httpx.URL("https://api.jina.ai/v1/embeddings")
        assert request.headers["Authorization"] == "Bearer jina_test_secret_secret" or (
            request.headers["Authorization"] == "Bearer jina_test_secret_key_do_not_log"
        )
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [0.1 * (i + 1)] * 8}
                    for i in range(len(body["input"]))
                ]
            },
        )

    settings = _jina_settings()
    provider = JinaEmbeddingProvider(
        settings=settings, transport=httpx.MockTransport(handler)
    )

    doc_vecs = provider.embed_documents(["Secret candidate skill text"])
    query_vec = provider.embed_query("Python backend developer")

    assert len(doc_vecs) == 1
    assert len(doc_vecs[0]) == 8
    assert len(query_vec) == 8

    assert captured_requests[0]["task"] == "retrieval.passage"
    assert captured_requests[0]["model"] == "jina-embeddings-v3"
    assert captured_requests[0]["dimensions"] == 8
    assert captured_requests[1]["task"] == "retrieval.query"

    logs = capsys.readouterr().out
    assert "jina_test_secret_key_do_not_log" not in logs
    assert "Secret candidate skill text" not in logs
    assert "Python backend developer" not in logs


def test_jina_provider_missing_api_key_raises_503() -> None:
    """Missing Jina API key raises 503 embedding_provider_unconfigured."""
    provider = JinaEmbeddingProvider(settings=_jina_settings(jina_api_key=None))
    with pytest.raises(AppException) as exc_info:
        provider.embed_documents(["hello"])

    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "embedding_provider_unconfigured"


@pytest.mark.parametrize(
    ("status_code", "expected_status", "expected_code"),
    [
        (401, 502, "embedding_auth_error"),
        (403, 502, "embedding_auth_error"),
        (429, 429, "embedding_rate_limited"),
        (500, 502, "embedding_provider_error"),
    ],
)
def test_jina_provider_http_errors(
    status_code: int, expected_status: int, expected_code: str
) -> None:
    """HTTP error responses map to controlled AppException codes."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status_code, json={"detail": "error"})
    )
    provider = JinaEmbeddingProvider(settings=_jina_settings(), transport=transport)

    with pytest.raises(AppException) as exc_info:
        provider.embed_documents(["test"])

    assert exc_info.value.status_code == expected_status
    assert exc_info.value.code == expected_code


def test_jina_provider_timeout_raises_504() -> None:
    """Request timeouts map to 504 embedding_timeout."""
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    provider = JinaEmbeddingProvider(
        settings=_jina_settings(),
        transport=httpx.MockTransport(timeout_handler),
    )

    with pytest.raises(AppException) as exc_info:
        provider.embed_query("test query")

    assert exc_info.value.status_code == 504
    assert exc_info.value.code == "embedding_timeout"


@pytest.mark.parametrize(
    "bad_vectors",
    [
        [[0.1, 0.2]],  # wrong dimension
        [[0.1] * 4, [0.1] * 4],  # wrong count
        [[0.1, 0.2, 0.3, True]],  # bool is invalid
        [[0.1, 0.2, 0.3, "bad"]],  # string is invalid
        [[0.1, 0.2, 0.3, float("nan")]],  # NaN
        [[0.1, 0.2, 0.3, float("inf")]],  # Infinity
    ],
)
def test_validate_embedding_vectors_rejects_invalid_outputs(
    bad_vectors: list[object],
) -> None:
    """Vector validator rejects wrong counts, dimensions, types, and non-finite values."""
    with pytest.raises(AppException) as exc_info:
        validate_embedding_vectors(bad_vectors, expected_count=1, expected_dimensions=4)

    assert exc_info.value.status_code == 502


def test_fake_embedding_provider_is_deterministic_and_normalized() -> None:
    """FakeEmbeddingProvider returns unit-normalized deterministic vectors."""
    fake = FakeEmbeddingProvider(dimensions=64)
    v1 = fake.embed_query("Python FastAPI PostgreSQL")
    v2 = fake.embed_documents(["Python FastAPI PostgreSQL"])[0]
    v3 = fake.embed_query("Java Spring Boot")

    assert len(v1) == 64
    assert v1 == v2
    assert v1 != v3
    norm = math.sqrt(sum(x * x for x in v1))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)


def test_jina_provider_sorts_out_of_order_indices() -> None:
    """Valid out-of-order response indices are reordered to match input order."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2] * 8},
                    {"index": 0, "embedding": [0.1] * 8},
                ]
            },
        )
    )
    provider = JinaEmbeddingProvider(settings=_jina_settings(), transport=transport)

    vectors = provider.embed_documents(["first", "second"])
    assert vectors == [[0.1] * 8, [0.2] * 8]


@pytest.mark.parametrize(
    "bad_data",
    [
        # Missing index field
        [{"embedding": [0.1] * 8}, {"index": 1, "embedding": [0.2] * 8}],
        # Duplicate indices
        [{"index": 0, "embedding": [0.1] * 8}, {"index": 0, "embedding": [0.2] * 8}],
        # Out-of-range positive index
        [{"index": 0, "embedding": [0.1] * 8}, {"index": 2, "embedding": [0.2] * 8}],
        # Out-of-range negative index
        [{"index": -1, "embedding": [0.1] * 8}, {"index": 0, "embedding": [0.2] * 8}],
    ],
)
def test_jina_provider_rejects_invalid_indices(bad_data: list[dict[str, object]]) -> None:
    """Missing, duplicate, or out-of-range response indices raise 502."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(200, json={"data": bad_data})
    )
    provider = JinaEmbeddingProvider(settings=_jina_settings(), transport=transport)

    with pytest.raises(AppException) as exc_info:
        provider.embed_documents(["first", "second"])

    assert exc_info.value.status_code == 502
    assert exc_info.value.code == "invalid_embedding_response"