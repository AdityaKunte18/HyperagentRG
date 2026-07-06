import os
import time

import pytest

from scripts.run_swe_bench import (
    apply_backend_overrides,
    build_run_id,
    close_hyperagent,
    create_run_dir,
    disable_autogen_response_cache,
    RunLimitExceeded,
    resolve_model_nick_name,
    run_with_timeout,
    write_run_summary,
)


def test_apply_backend_overrides_for_vllm(monkeypatch):
    monkeypatch.delenv("HYPERAGENT_LLM_MODEL", raising=False)
    monkeypatch.delenv("HYPERAGENT_LLM_BASE_URL", raising=False)
    monkeypatch.delenv("HYPERAGENT_LLM_API_KEY", raising=False)

    apply_backend_overrides(
        provider="vllm",
        model="meta-llama/Meta-Llama-3-8B-Instruct",
        base_url="http://localhost:5200/v1",
        api_key="EMPTY",
    )

    assert "meta-llama/Meta-Llama-3-8B-Instruct" == os.environ["HYPERAGENT_LLM_MODEL"]
    assert "http://localhost:5200/v1" == os.environ["HYPERAGENT_LLM_BASE_URL"]
    assert "EMPTY" == os.environ["HYPERAGENT_LLM_API_KEY"]


def test_auto_backend_rejects_ambiguous_cli_overrides():
    with pytest.raises(RuntimeError, match="Use --provider openai or --provider vllm"):
        apply_backend_overrides(provider="auto", model="some-model")


def test_resolve_model_nick_name_defaults_to_backend_name():
    assert resolve_model_nick_name(None, {"name": "local-vllm"}) == "local-vllm"
    assert resolve_model_nick_name("custom-name", {"name": "local-vllm"}) == "custom-name"


def test_disable_autogen_response_cache_sets_all_role_configs_to_none():
    llm_configs = {
        "name": "local-vllm",
        "nav": [{"model": "nav-model"}],
        "edit": [{"model": "edit-model", "cache_seed": 41}],
        "exec": [{"model": "exec-model"}],
        "plan": [{"model": "plan-model"}],
        "type": "patch",
    }

    updated = disable_autogen_response_cache(llm_configs)

    for role in ("nav", "edit", "exec", "plan"):
        assert updated[role][0]["cache_seed"] is None


def test_disable_autogen_response_cache_does_not_mutate_input():
    llm_configs = {
        "name": "local-vllm",
        "nav": [{"model": "nav-model"}],
        "edit": [{"model": "edit-model", "cache_seed": 41}],
        "exec": [{"model": "exec-model"}],
        "plan": [{"model": "plan-model"}],
        "type": "patch",
    }

    disable_autogen_response_cache(llm_configs)

    assert "cache_seed" not in llm_configs["nav"][0]
    assert llm_configs["edit"][0]["cache_seed"] == 41


def test_build_run_id_uses_timestamp_and_instance_id():
    assert (
        build_run_id("astropy__astropy-12907", timestamp="20260422_215824")
        == "run_20260422_215824__astropy__astropy-12907"
    )


def test_create_run_dir_uses_direct_run_folder(tmp_path):
    run_dir, run_id = create_run_dir(
        tmp_path,
        "astropy__astropy-12907",
        run_id="run_20260422_215528__astropy__astropy-12907",
    )

    assert run_id == "run_20260422_215528__astropy__astropy-12907"
    assert run_dir == tmp_path / "run_20260422_215528__astropy__astropy-12907"
    assert run_dir.is_dir()


def test_run_with_timeout_returns_function_result():
    assert run_with_timeout(lambda: "patch", 1.0) == "patch"


def test_run_with_timeout_raises_on_limit_exceeded():
    with pytest.raises(RunLimitExceeded):
        run_with_timeout(lambda: time.sleep(0.05), 0.01)


def test_write_run_summary_persists_json(tmp_path):
    summary = {"status": "limit_exceeded", "timed_out": True}
    write_run_summary(tmp_path, summary)

    assert (tmp_path / "run_summary.json").read_text(encoding="utf-8").strip().startswith("{")


def test_close_hyperagent_stops_unique_executors_once():
    class DummyExecutor:
        def __init__(self):
            self.stop_calls = 0

        def stop(self):
            self.stop_calls += 1

    class DummyAgent:
        def __init__(self, executor=None, children=None):
            self._code_executor = executor
            self.groupchat = type("GroupChat", (), {"agents": children or []})()
            self.chat_manager = None

    shared_executor = DummyExecutor()
    nested_agent = DummyAgent(executor=shared_executor)
    root_agent = DummyAgent(executor=shared_executor, children=[nested_agent])
    user_proxy = DummyAgent(executor=DummyExecutor())
    pilot = type("Pilot", (), {"system": root_agent, "user_proxy": user_proxy})()

    closed = close_hyperagent(pilot)

    assert shared_executor.stop_calls == 1
    assert user_proxy._code_executor.stop_calls == 1
    assert len(closed) == 2
