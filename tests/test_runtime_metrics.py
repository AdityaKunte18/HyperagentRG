import importlib
import threading

from hyperagent.telemetry import (
    RunMetricsSession,
    active_agent_scope,
    get_active_agent_scope,
    get_current_run_session,
    parse_delegation_directive,
    parse_prometheus_metric_names,
    parse_prometheus_metric_alias_sums,
    parse_prometheus_metric_sums,
    reset_current_run_session,
    set_current_run_session,
)


hyperagent_module = importlib.import_module("hyperagent")


def test_parse_delegation_directive_extracts_agent_and_subgoal():
    directive = parse_delegation_directive(
        "Thought: inspect the code\nIntern Name: Codebase Editor\nSubgoal: Update separability handling.\n"
    )

    assert directive == {
        "agent_role": "editor",
        "intern_name": "Codebase Editor",
        "normalized_subgoal": "Update separability handling.",
    }


def test_parse_prometheus_metric_sums_aggregates_labeled_counters():
    metrics_text = """
# HELP vllm:prompt_tokens_total Number of prefill tokens processed.
vllm:prompt_tokens_total{model_name="a"} 10
vllm:prompt_tokens_total{model_name="b"} 5
vllm:generation_tokens_total{model_name="a"} 3
vllm:request_success_total{finished_reason="stop"} 2
vllm:request_success_total{finished_reason="length"} 1
"""

    parsed = parse_prometheus_metric_sums(
        metrics_text,
        (
            "vllm:prompt_tokens_total",
            "vllm:generation_tokens_total",
            "vllm:request_success_total",
        ),
    )

    assert parsed["vllm:prompt_tokens_total"] == 15.0
    assert parsed["vllm:generation_tokens_total"] == 3.0
    assert parsed["vllm:request_success_total"] == 3.0


def test_parse_prometheus_metric_alias_sums_supports_renamed_counters():
    metrics_text = """
vllm:prompt_tokens{model_name="a"} 15
vllm:generation_tokens{model_name="a"} 7
vllm:request_success{model_name="a",finished_reason="stop"} 2
vllm:prefix_cache_queries{model_name="a"} 128
vllm:prefix_cache_hits{model_name="a"} 96
"""

    parsed, matched = parse_prometheus_metric_alias_sums(
        metrics_text,
        {
            "vllm:prompt_tokens_total": ("vllm:prompt_tokens_total", "vllm:prompt_tokens"),
            "vllm:generation_tokens_total": ("vllm:generation_tokens_total", "vllm:generation_tokens"),
            "vllm:request_success_total": ("vllm:request_success_total", "vllm:request_success"),
            "vllm:prefix_cache_queries": ("vllm:prefix_cache_queries",),
            "vllm:prefix_cache_hits": ("vllm:prefix_cache_hits",),
        },
    )

    assert parsed["vllm:prompt_tokens_total"] == 15.0
    assert parsed["vllm:generation_tokens_total"] == 7.0
    assert parsed["vllm:request_success_total"] == 2.0
    assert parsed["vllm:prefix_cache_queries"] == 128.0
    assert parsed["vllm:prefix_cache_hits"] == 96.0
    assert matched["vllm:prompt_tokens_total"] == ["vllm:prompt_tokens"]
    assert matched["vllm:request_success_total"] == ["vllm:request_success"]


def test_parse_prometheus_metric_names_deduplicates_sample_names():
    metrics_text = """
# HELP process_cpu_seconds_total Total user and system CPU time spent in seconds.
process_cpu_seconds_total 10.0
process_cpu_seconds_total 11.0
python_info{version="3.10.20"} 1.0
"""

    assert parse_prometheus_metric_names(metrics_text) == [
        "process_cpu_seconds_total",
        "python_info",
    ]


def test_vllm_snapshot_records_successful_scrape_without_matching_counters(monkeypatch):
    class Response:
        text = """
python_gc_objects_collected_total{generation="0"} 53490.0
process_cpu_seconds_total 10.69
"""

        def raise_for_status(self):
            return None

    monkeypatch.setattr("hyperagent.telemetry.requests.get", lambda *args, **kwargs: Response())

    session = RunMetricsSession(
        run_id="run-1",
        backend="local-vllm",
        model="test-model",
        instance_id="astropy__astropy-12907",
        base_url="http://localhost:5200/v1",
    )

    snapshot, matched, observed = session._fetch_vllm_snapshot()

    assert session.vllm_snapshot["collection_status"] == "collected_no_matching_vllm_metrics"
    assert observed == ["python_gc_objects_collected_total", "process_cpu_seconds_total"]
    assert matched["vllm:prompt_tokens_total"] == []
    assert snapshot["vllm:prompt_tokens_total"] is None


def test_run_metrics_session_payload_uses_executed_vllm_requests_only():
    session = RunMetricsSession(
        run_id="run-1",
        backend="local-vllm",
        model="test-model",
        instance_id="astropy__astropy-12907",
    )
    session.start_ts = "2026-04-22T12:00:00+00:00"
    session.end_ts = "2026-04-22T12:00:05+00:00"
    session.wall_solve_time_s = 5.0
    session.record_context_trim(trimmed=True, dropped_messages=2)
    session.record_llm_request(
        {
            "request_index": 1,
            "request_latency_s": 1.2,
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "cache_hit": False,
            "executed_on_vllm": True,
            "backend_counters_delta": {
                "vllm:request_success_total": 1.0,
                "vllm:prompt_tokens_total": 10.0,
                "vllm:generation_tokens_total": 4.0,
            },
        }
    )
    session.record_llm_request(
        {
            "request_index": 2,
            "request_latency_s": 0.4,
            "prompt_tokens": 3,
            "completion_tokens": 1,
            "total_tokens": 4,
            "cache_hit": False,
            "executed_on_vllm": True,
            "backend_counters_delta": {
                "vllm:request_success_total": 1.0,
                "vllm:prompt_tokens_total": 3.0,
                "vllm:generation_tokens_total": 1.0,
            },
        }
    )
    session.record_llm_request(
        {
            "request_index": 3,
            "request_latency_s": 0.0,
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "cache_hit": True,
            "cache_kind": "exact_request",
            "executed_on_vllm": True,
        }
    )
    session.record_tool_stage({"tool_stage_index": 1, "executed": True, "cache_hit": False})
    session.record_tool_stage({"tool_stage_index": 2, "executed": False, "cache_hit": True})

    payload = session.to_payload()

    assert payload["run"]["instance_id"] == "astropy__astropy-12907"
    assert payload["run"]["total_prompt_tokens"] == 13
    assert payload["run"]["total_completion_tokens"] == 5
    assert payload["run"]["total_prefill_tokens"] == 13
    assert payload["run"]["prefill_to_decode_ratio"] == 13 / 5
    assert payload["run"]["lm_only_solve_time_s"] == 1.6
    assert payload["run"]["num_turns_context_trimmed"] == 1
    assert payload["run"]["total_dropped_context_messages"] == 2
    assert payload["run"]["num_llm_requests_executed"] == 2
    assert payload["run"]["num_tool_stages_executed"] == 1
    assert payload["cache"]["num_cache_hits"] == 2
    assert payload["cache"]["num_llm_cache_hits"] == 1
    assert payload["cache"]["num_exact_request_cache_hits"] == 1
    assert payload["cache"]["num_stage_reuse_hits"] == 0
    assert payload["cache"]["num_tool_cache_hits"] == 1
    assert payload["cache"]["num_normalized_stage_reuse_hits"] == 0
    assert payload["cache"]["num_relaxed_stage_reuse_hits"] == 0
    assert payload["cache"]["num_normalized_tool_cache_hits"] == 0
    assert payload["cache"]["num_post_tool_reply_hits"] == 0
    assert payload["cache"]["num_executor_repeat_hits"] == 0
    assert payload["cache"]["normalized_cache_key_version"] == 3
    assert payload["cache"]["executor_repeat_enabled"] is False
    assert payload["cache"]["num_vllm_requests_executed"] == 2
    assert payload["cache"]["num_vllm_requests_avoided"] == 1
    assert payload["provenance"]["num_llm_requests_served_by_vllm"] == 2
    assert payload["provenance"]["num_llm_requests_not_observed_on_vllm_backend"] == 1
    assert payload["provenance"]["num_llm_requests_with_unknown_vllm_provenance"] == 0


def test_trim_messages_to_budget_reports_trim_stats(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_LLM_MAX_CONTEXT", "256")
    monkeypatch.setenv("HYPERAGENT_LLM_RESERVED_OUTPUT_TOKENS", "0")
    monkeypatch.setenv("HYPERAGENT_LLM_CONTEXT_SAFETY_MARGIN", "0")

    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "A" * 1200},
        {"role": "assistant", "content": "B" * 1200},
        {"role": "user", "content": "C" * 1200},
        {"role": "assistant", "content": "D" * 1200},
    ]

    trimmed, trim_stats = hyperagent_module._trim_messages_to_budget(messages, return_stats=True)

    assert trim_stats["trimmed"] is True
    assert len(trimmed) < len(messages) or any(
        len(message["content"]) < len(original["content"])
        for message, original in zip(trimmed, messages[: len(trimmed)])
        if "content" in message and "content" in original
    )


def test_run_session_and_agent_scope_fallbacks_cross_thread_boundaries():
    session = RunMetricsSession(run_id="run-thread", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)
    observed = {}

    try:
        with active_agent_scope("Editor"):
            thread = threading.Thread(
                target=lambda: observed.update(
                    {
                        "session": get_current_run_session(),
                        "agent_scope": get_active_agent_scope(),
                    }
                )
            )
            thread.start()
            thread.join()
    finally:
        reset_current_run_session(token)

    assert observed["session"] is session
    assert observed["agent_scope"] == "Editor"
