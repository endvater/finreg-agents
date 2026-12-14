"""Tests für die Routing-Durchsetzung in der Pipeline (Block J-bis, Enforcement)."""

from unittest.mock import Mock, patch

import pytest

from agents.embedding_factory import build_embedding
from agents.llm_factory import build_llm
from governance.routing import validate_local_endpoint
from pipeline import AuditPipeline


def _pipe(**kw):
    base = dict(input_dir="./demo", regulatorik="gwg", provider="anthropic")
    base.update(kw)
    return AuditPipeline(**base)


def test_enforce_confidential_forces_local_llm_and_embeddings():
    p = _pipe(
        data_class="confidential", enforce_routing=True, embedding_provider="openai"
    )
    p._resolve_routing()
    assert p.provider == "ollama"  # LLM lokal erzwungen
    assert p.embedding_provider == "fastembed"  # Embeddings lokal erzwungen
    assert p._route_enforced is True


def test_deprecated_flag_cannot_disable_local_embedding_requirement():
    with pytest.warns(DeprecationWarning, match="veraltet"):
        p = _pipe(provider="ollama", enforce_routing=False, embedding_provider="openai")
    with pytest.raises(ValueError, match="lokale Verarbeitung"):
        p.run()


@pytest.mark.parametrize(
    "host, expected",
    [
        ("localhost:11434", "http://localhost:11434"),
        ("127.0.0.1:1234", "http://127.0.0.1:1234"),
        ("0.0.0.0:11434", "http://127.0.0.1:11434"),
        ("0.0.0.0", "http://127.0.0.1:11434"),
        ("[::1]:11434", "http://[::1]:11434"),
        ("https://ollama:443", "https://ollama:443"),
    ],
)
def test_ollama_clients_use_the_approved_endpoint(monkeypatch, host, expected):
    monkeypatch.setenv("OLLAMA_HOST", host)
    assert validate_local_endpoint() == expected
    embeddings = Mock()
    with (
        patch("langchain_ollama.ChatOllama") as chat,
        patch.dict("sys.modules", {"llama_index.embeddings.ollama": embeddings}),
    ):
        build_llm("ollama")
        build_embedding("ollama")
    assert chat.call_args.kwargs["base_url"] == expected
    assert embeddings.OllamaEmbedding.call_args.kwargs["base_url"] == expected


@pytest.mark.parametrize(
    "host",
    [
        "external.invalid:11434",
        "localhost@external.invalid:11434",
        "external.invalid@localhost:11434",
        "ftp://localhost:11434",
        "localhost:65536",
    ],
)
def test_invalid_or_unapproved_endpoints_stay_blocked(monkeypatch, host):
    monkeypatch.setenv("OLLAMA_HOST", host)
    monkeypatch.delenv("FINREG_LOCAL_OLLAMA_HOSTS", raising=False)
    with pytest.raises(ValueError):
        validate_local_endpoint()


def test_public_data_class_allows_hosted_even_with_enforce():
    p = _pipe(data_class="public", enforce_routing=True, embedding_provider="openai")
    p._resolve_routing()
    assert p.provider == "anthropic"
    assert p.embedding_provider == "openai"
    assert p._route_enforced is False


def test_enforce_keeps_already_local_provider():
    p = _pipe(provider="ollama", data_class="confidential", enforce_routing=True)
    p._resolve_routing()
    assert p.provider == "ollama"
    # bereits lokal → kein erzwungener Wechsel nötig
    assert p._route_enforced is False
