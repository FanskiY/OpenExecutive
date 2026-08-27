from __future__ import annotations

import pytest

from openexecutive.config import Settings


def _build(monkeypatch: pytest.MonkeyPatch, **env: str) -> Settings:
    for key in (
        "ANTHROPIC_API_KEY",
        "OPENROUTER_ENABLED",
        "OPENROUTER_API_KEY",
        "LOCAL_MODELS_ENABLED",
        "LOCAL_BASE_URL",
        "AGENT_RUNTIME_ENABLED",
        "AGENT_RUNTIME_BASE_URL",
        "AGENT_RUNTIME_TOKEN",
        "DEFAULT_MODEL",
        "ROUTING_MODEL",
        "DEEP_REASONING_MODEL",
        "RESEARCH_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("EXEC_EMAIL_ADDRESS", "ceo.test@example.com")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)


def test_agent_runtime_allows_boot_without_anthropic_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _build(
        monkeypatch,
        AGENT_RUNTIME_ENABLED="true",
        AGENT_RUNTIME_BASE_URL="https://agent.internal",
        AGENT_RUNTIME_TOKEN="oert_workspace-secret",
    )
    assert settings.anthropic_api_key is None
    assert settings.agent_runtime_enabled is True
    assert settings.default_model == "agent:primary"
    assert settings.routing_model == "agent:fast"
    assert settings.deep_reasoning_model == "agent:deep"
    assert settings.research_model == "agent:primary"


def test_agent_runtime_preserves_explicit_legacy_logical_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _build(
        monkeypatch,
        AGENT_RUNTIME_ENABLED="true",
        AGENT_RUNTIME_TOKEN="oert_workspace-secret",
        DEFAULT_MODEL="legacy-primary",
        ROUTING_MODEL="legacy-fast",
        DEEP_REASONING_MODEL="legacy-deep",
        RESEARCH_MODEL="legacy-research",
    )
    assert settings.default_model == "legacy-primary"
    assert settings.routing_model == "legacy-fast"
    assert settings.deep_reasoning_model == "legacy-deep"
    assert settings.research_model == "legacy-research"


def test_agent_runtime_requires_workspace_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="AGENT_RUNTIME_TOKEN"):
        _build(monkeypatch, AGENT_RUNTIME_ENABLED="true")


def test_agent_runtime_url_rejects_embedded_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="must not contain credentials"):
        _build(
            monkeypatch,
            AGENT_RUNTIME_ENABLED="true",
            AGENT_RUNTIME_BASE_URL="https://user:pass@agent.internal",
            AGENT_RUNTIME_TOKEN="oert_workspace-secret",
        )


def test_agent_runtime_url_requires_https_outside_loopback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ValueError, match="must use HTTPS"):
        _build(
            monkeypatch,
            AGENT_RUNTIME_ENABLED="true",
            AGENT_RUNTIME_BASE_URL="http://agent.internal",
            AGENT_RUNTIME_TOKEN="oert_workspace-secret",
        )
