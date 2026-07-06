import pytest

from hyperagent.constants import (
    build_default_llm_configs,
    detect_configured_llm_backend,
    get_model_name_from_llm_configs,
)


def _clear_llm_env(monkeypatch):
    for key in (
        "HYPERAGENT_LLM_MODEL",
        "HYPERAGENT_LLM_BASE_URL",
        "HYPERAGENT_LLM_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_MODEL",
        "OPENAI_BASE_URL",
        "ANTHROPIC_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)


def test_auto_prefers_vllm_over_openai(monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("HYPERAGENT_LLM_MODEL", "meta-llama/Meta-Llama-3-8B-Instruct")
    monkeypatch.setenv("HYPERAGENT_LLM_BASE_URL", "http://localhost:5200/v1")
    monkeypatch.setenv("HYPERAGENT_LLM_API_KEY", "EMPTY")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.4-mini")

    config = build_default_llm_configs()

    assert detect_configured_llm_backend() == "vllm"
    assert config["name"] == "local-vllm"
    assert config["nav"][0]["base_url"] == "http://localhost:5200/v1"
    assert get_model_name_from_llm_configs(config) == "meta-llama/Meta-Llama-3-8B-Instruct"


def test_explicit_openai_backend_uses_openai_env(monkeypatch):
    _clear_llm_env(monkeypatch)
    monkeypatch.setenv("HYPERAGENT_LLM_MODEL", "local-model")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("OPENAI_MODEL", "gpt-5.4-mini")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    config = build_default_llm_configs(provider="openai")

    assert config["name"] == "openai"
    assert config["nav"][0]["model"] == "gpt-5.4-mini"
    assert config["nav"][0]["base_url"] == "https://api.openai.com/v1"


def test_explicit_vllm_requires_local_model(monkeypatch):
    _clear_llm_env(monkeypatch)

    with pytest.raises(RuntimeError, match="HYPERAGENT_LLM_MODEL"):
        build_default_llm_configs(provider="vllm")
