import importlib
import re
import threading

from autogen import ConversableAgent

from hyperagent.agents.plan_seeking import (
    GroundedUserProxyAgent,
    _contains_python_tool_action,
    _contains_shell_action,
)
from hyperagent.telemetry import RunMetricsSession, reset_current_run_session, set_current_run_session


hyperagent_module = importlib.import_module("hyperagent")


class _FakeUsage:
    def __init__(self, prompt_tokens, completion_tokens, total_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens


class _FakeResponse:
    def __init__(self, content):
        self.content = content
        self.usage = _FakeUsage(prompt_tokens=11, completion_tokens=5, total_tokens=16)


class _FakeLLMClient:
    def __init__(self):
        self.calls = 0

    def create(self, **kwargs):
        self.calls += 1
        return _FakeResponse("Final Answer: cached planner reply")

    def extract_text_or_completion_object(self, response):
        return [response.content]


class _FakeAgent:
    name = "Planner"

    def _normalize_name(self, value):
        return value


class _FakeCodeBlock:
    def __init__(self, language, code):
        self.language = language
        self.code = code


class _FakeCodeResult:
    def __init__(self, exit_code, output):
        self.exit_code = exit_code
        self.output = output


class _FakeCodeExtractor:
    def extract_code_blocks(self, content):
        return [
            _FakeCodeBlock(language, code)
            for language, code in re.findall(r"```([^\n]*)\n(.*?)```", content, re.S)
        ]


class _FakeExecutor:
    def __init__(self):
        self.code_extractor = _FakeCodeExtractor()
        self.calls = 0

    def execute_code_blocks(self, code_blocks):
        self.calls += 1
        return _FakeCodeResult(0, "File: astropy/modeling/separable.py")


def test_llm_cache_reuses_identical_requests(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-1", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()
    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "hello"},
    ]

    try:
        first = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in messages],
            cache=None,
        )
        second = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert first == "Final Answer: cached planner reply"
    assert second == first
    assert llm_client.calls == 1
    assert len(session.llm_requests) == 2
    assert session.llm_requests[0]["cache_hit"] is False
    assert session.llm_requests[1]["cache_hit"] is True
    assert session.llm_requests[1]["llm_response_cache_hit"] is True
    assert session.llm_requests[1]["stage_reuse_cache_hit"] is False
    assert session.llm_requests[1]["served_by_vllm"] is False
    assert session.llm_requests[1]["backend_provenance"] == "exact_request_cache"
    assert session.num_llm_cache_hits == 1
    assert session.num_stage_reuse_hits == 0
    assert session.num_normalized_stage_reuse_hits == 0
    assert session.num_post_tool_reply_hits == 0
    assert session.num_vllm_requests_executed == 1
    assert session.num_vllm_requests_avoided == 1


def test_strict_stage_reuse_reuses_identical_tail_with_different_earlier_history(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-strict-stage-reuse", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()

    shared_tail = [
        {"role": "assistant", "content": "Thought: keep working through the same local state."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]
    first_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Investigate separability."},
        *shared_tail,
    ]
    second_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Different earlier history."},
        {"role": "assistant", "content": "Thought: a totally different earlier branch happened."},
        *shared_tail,
    ]

    try:
        first = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in first_messages],
            cache=None,
        )
        second = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in second_messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert first == "Final Answer: cached planner reply"
    assert second == first
    assert llm_client.calls == 1
    assert len(session.llm_requests) == 2
    assert session.llm_requests[0]["cache_hit"] is False
    assert session.llm_requests[1]["cache_hit"] is True
    assert session.llm_requests[1]["cache_kind"] == "strict_stage_reuse"
    assert session.llm_requests[1]["cache_source_request_index"] == 1
    assert session.llm_requests[1]["llm_response_cache_hit"] is False
    assert session.llm_requests[1]["stage_reuse_cache_hit"] is True
    assert session.llm_requests[1]["strict_stage_reuse_hit"] is True
    assert session.llm_requests[1]["normalized_stage_reuse_hit"] is False
    assert session.llm_requests[1]["served_by_vllm"] is False
    assert session.llm_requests[1]["backend_provenance"] == "stage_reuse_cache"
    assert session.num_llm_cache_hits == 0
    assert session.num_stage_reuse_hits == 1
    assert session.num_normalized_stage_reuse_hits == 0
    assert session.num_post_tool_reply_hits == 0
    assert session.num_vllm_requests_executed == 1
    assert session.num_vllm_requests_avoided == 1


def test_normalized_stage_reuse_reuses_grounded_followup_across_different_histories(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-normalized-stage-reuse", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()

    shared_suffix = [
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]
    first_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Investigate separability."},
        *shared_suffix,
    ]
    second_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Different earlier history."},
        {"role": "assistant", "content": "Thought: something else happened earlier."},
        *shared_suffix,
    ]

    try:
        first = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in first_messages],
            cache=None,
        )
        second = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in second_messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert first == "Final Answer: cached planner reply"
    assert second == first
    assert llm_client.calls == 1
    assert len(session.llm_requests) == 2
    assert session.llm_requests[0]["cache_hit"] is False
    assert session.llm_requests[1]["cache_hit"] is True
    assert session.llm_requests[1]["cache_kind"] == "normalized_stage_reuse"
    assert session.llm_requests[1]["cache_source_request_index"] == 1
    assert session.llm_requests[1]["llm_response_cache_hit"] is False
    assert session.llm_requests[1]["stage_reuse_cache_hit"] is True
    assert session.llm_requests[1]["strict_stage_reuse_hit"] is False
    assert session.llm_requests[1]["normalized_stage_reuse_hit"] is True
    assert session.llm_requests[1]["served_by_vllm"] is False
    assert session.llm_requests[1]["backend_provenance"] == "stage_reuse_cache"
    assert session.num_llm_cache_hits == 0
    assert session.num_stage_reuse_hits == 1
    assert session.num_normalized_stage_reuse_hits == 1
    assert session.num_post_tool_reply_hits == 0
    assert session.num_vllm_requests_executed == 1
    assert session.num_vllm_requests_avoided == 1


def test_relaxed_stage_reuse_ignores_non_action_pre_anchor_text(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-relaxed-stage-reuse", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()

    observation = {
        "role": "user",
        "content": (
            "Observation:\n"
            "File: astropy/modeling/separable.py\n"
            "def separability_matrix(...):\n"
            "    pass\n"
        ),
    }
    first_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Investigate separability."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect the implementation.\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        },
        observation,
    ]
    second_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Different earlier history."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect the same implementation with a different note.\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        },
        observation,
    ]

    try:
        first = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in first_messages],
            cache=None,
        )
        second = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in second_messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert first == "Final Answer: cached planner reply"
    assert second == first
    assert llm_client.calls == 1
    assert len(session.llm_requests) == 2
    assert session.llm_requests[1]["cache_hit"] is True
    assert session.llm_requests[1]["cache_kind"] == "relaxed_stage_reuse"
    assert session.llm_requests[1]["stage_reuse_cache_hit"] is True
    assert session.llm_requests[1]["strict_stage_reuse_hit"] is False
    assert session.llm_requests[1]["normalized_stage_reuse_hit"] is False
    assert session.llm_requests[1]["relaxed_stage_reuse_hit"] is True
    assert session.llm_requests[1]["backend_provenance"] == "stage_reuse_cache"
    assert session.num_stage_reuse_hits == 1
    assert session.num_normalized_stage_reuse_hits == 0
    assert session.num_relaxed_stage_reuse_hits == 1
    assert session.num_vllm_requests_executed == 1
    assert session.num_vllm_requests_avoided == 1


def test_normalized_stage_reuse_misses_when_observation_changes(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-normalized-stage-miss", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()

    first_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Investigate separability."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]
    second_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Different earlier history."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    return changed\n"
            ),
        },
    ]

    try:
        hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in first_messages],
            cache=None,
        )
        hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in second_messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert llm_client.calls == 2
    assert len(session.llm_requests) == 2
    assert session.llm_requests[1]["cache_hit"] is False
    assert session.num_stage_reuse_hits == 0
    assert session.num_normalized_stage_reuse_hits == 0
    assert session.num_post_tool_reply_hits == 0


def test_post_tool_reply_misses_when_action_signature_changes(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(
        run_id="run-normalized-stage-pre-anchor-miss",
        backend="local-vllm",
        model="test-model",
    )
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()

    first_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Investigate separability."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file and summarize the implementation.\n"
                "Action:\n```python\n"
                "result = open_file_gen._run(relative_file_path='astropy/modeling/separable.py', keywords=['separability_matrix'])\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]
    second_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Different earlier history."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file and draft a code change.\n"
                "Action:\n```python\n"
                "result = open_file_gen._run(relative_file_path='astropy/modeling/core.py', keywords=['CompoundModel'])\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]

    try:
        hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in first_messages],
            cache=None,
        )
        hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in second_messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert llm_client.calls == 2
    assert len(session.llm_requests) == 2
    assert session.llm_requests[1]["cache_hit"] is False
    assert session.num_stage_reuse_hits == 0
    assert session.num_normalized_stage_reuse_hits == 0
    assert session.num_post_tool_reply_hits == 0


def test_post_tool_reply_misses_when_pre_anchor_differs(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(
        run_id="run-post-tool-reply-pre-anchor-miss",
        backend="local-vllm",
        model="test-model",
    )
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()

    first_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Investigate separability."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file and summarize the implementation.\n"
                "Action:\n```python\n"
                "result = open_file_gen._run(relative_file_path='astropy/modeling/separable.py', keywords=['separability_matrix'])\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]
    second_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Different earlier history."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file and draft a code change.\n"
                "Action:\n```python\n"
                "result = open_file_gen._run(relative_file_path='astropy/modeling/separable.py', keywords=['separability_matrix'])\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]

    session.lookup_any_stage_reuse = lambda **kwargs: (None, None)

    try:
        hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in first_messages],
            cache=None,
        )
        hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in second_messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert llm_client.calls == 2
    assert len(session.llm_requests) == 2
    assert session.llm_requests[1]["cache_hit"] is False
    assert session.num_stage_reuse_hits == 0
    assert session.num_normalized_stage_reuse_hits == 0
    assert session.num_post_tool_reply_hits == 0


def test_post_tool_reply_reuses_same_local_context_with_different_earlier_history(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(
        run_id="run-post-tool-reply-reuse",
        backend="local-vllm",
        model="test-model",
    )
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()

    first_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Investigate separability."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file and summarize the implementation.\n"
                "Action:\n```python\n"
                "result = open_file_gen._run(relative_file_path='astropy/modeling/separable.py', keywords=['separability_matrix'])\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]
    second_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "Different earlier history."},
        {"role": "assistant", "content": "Thought: I went down a different earlier branch first."},
        {
            "role": "assistant",
            "content": (
                "Thought: inspect file and summarize the implementation.\n"
                "Action:\n```python\n"
                "result = open_file_gen._run(relative_file_path='astropy/modeling/separable.py', keywords=['separability_matrix'])\n"
                "print(result)\n```\n"
            ),
        },
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File: astropy/modeling/separable.py\n"
                "def separability_matrix(...):\n"
                "    pass\n"
            ),
        },
    ]

    session.lookup_any_stage_reuse = lambda **kwargs: (None, None)

    try:
        first = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in first_messages],
            cache=None,
        )
        second = hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in second_messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert first == "Final Answer: cached planner reply"
    assert second == first
    assert llm_client.calls == 1
    assert len(session.llm_requests) == 2
    assert session.llm_requests[0]["cache_hit"] is False
    assert session.llm_requests[1]["cache_hit"] is True
    assert session.llm_requests[1]["cache_kind"] == "post_tool_reply"
    assert session.llm_requests[1]["cache_source_request_index"] == 1
    assert session.llm_requests[1]["llm_response_cache_hit"] is False
    assert session.llm_requests[1]["stage_reuse_cache_hit"] is False
    assert session.llm_requests[1]["post_tool_reply_hit"] is True
    assert session.llm_requests[1]["served_by_vllm"] is False
    assert session.llm_requests[1]["backend_provenance"] == "post_tool_reply_cache"
    assert session.num_llm_cache_hits == 0
    assert session.num_stage_reuse_hits == 0
    assert session.num_post_tool_reply_hits == 1
    assert session.num_vllm_requests_executed == 1
    assert session.num_vllm_requests_avoided == 1


def test_normalized_stage_reuse_requires_grounded_action_context(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(
        run_id="run-normalized-stage-requires-action",
        backend="local-vllm",
        model="test-model",
    )
    token = set_current_run_session(session)
    llm_client = _FakeLLMClient()

    first_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "assistant", "content": "Thought: we should inspect the latest observation."},
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File not found, please check the path again\n"
            ),
        },
    ]
    second_messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "assistant", "content": "Thought: we should inspect the latest observation again."},
        {
            "role": "user",
            "content": (
                "Observation:\n"
                "File not found, please check the path again\n"
            ),
        },
    ]

    try:
        hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in first_messages],
            cache=None,
        )
        hyperagent_module._generate_oai_reply_from_client_compatible(
            _FakeAgent(),
            llm_client,
            [dict(message) for message in second_messages],
            cache=None,
        )
    finally:
        reset_current_run_session(token)

    assert llm_client.calls == 2
    assert len(session.llm_requests) == 2
    assert session.llm_requests[1]["cache_hit"] is False
    assert session.num_stage_reuse_hits == 0
    assert session.num_normalized_stage_reuse_hits == 0
    assert session.num_post_tool_reply_hits == 0


def test_tool_cache_reuses_read_only_interpreter_observation(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-2", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)

    agent = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_python_tool_action,
    )

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 0, "File: astropy/modeling/separable.py"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        }
    ]

    try:
        first = agent.generate_code_execution_reply(messages=messages)
        second = agent.generate_code_execution_reply(messages=messages)
    finally:
        reset_current_run_session(token)

    assert first[0] is True
    assert second[0] is True
    assert first[1] == second[1]
    assert call_count["count"] == 1
    assert len(session.tool_stages) == 2
    assert session.tool_stages[0]["cache_hit"] is False
    assert session.tool_stages[1]["cache_hit"] is True
    assert session.tool_stages[1]["cache_kind"] == "tool_cache"
    assert session.tool_stages[1]["executed"] is False
    assert session.tool_stages[1]["tool_cache_hit"] is True
    assert session.tool_stages[1]["tool_stage_provenance"] == "tool_cache"
    assert session.num_tool_cache_hits == 1


def test_tool_cache_reuses_failed_read_only_interpreter_observation(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-failed-tool", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)

    agent = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_python_tool_action,
    )

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 1, "File not found: astropy/modeling/missing.py"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect missing file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/missing.py')\n"
                "print(result)\n```\n"
            ),
        }
    ]

    try:
        first = agent.generate_code_execution_reply(messages=messages)
        second = agent.generate_code_execution_reply(messages=messages)
    finally:
        reset_current_run_session(token)

    assert first[0] is True
    assert second[0] is True
    assert first[1] == second[1]
    assert call_count["count"] == 1
    assert len(session.tool_stages) == 2
    assert session.tool_stages[0]["success"] is False
    assert session.tool_stages[0]["cache_hit"] is False
    assert session.tool_stages[1]["success"] is False
    assert session.tool_stages[1]["cache_hit"] is True
    assert session.tool_stages[1]["cache_kind"] == "tool_cache"
    assert session.tool_stages[1]["executed"] is False
    assert session.num_tool_cache_hits == 1


def test_normalized_tool_cache_reuses_equivalent_open_file_action(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-normalized-tool", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)

    agent = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_python_tool_action,
    )

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 0, "File: astropy/modeling/separable.py"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    first_messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py', start_line=1, end_line=5)\n"
                "print(result)\n```\n"
            ),
        }
    ]
    second_messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect file again\n"
                "Action:\n```python\n"
                "response = open_file._run( relative_file_path = 'astropy/modeling/separable.py', start_line = 1, end_line = 5 )\n"
                "print(response)\n```\n"
            ),
        }
    ]

    try:
        first = agent.generate_code_execution_reply(messages=first_messages)
        second = agent.generate_code_execution_reply(messages=second_messages)
    finally:
        reset_current_run_session(token)

    assert first[0] is True
    assert second[0] is True
    assert first[1] == second[1]
    assert call_count["count"] == 1
    assert len(session.tool_stages) == 2
    assert session.tool_stages[0]["cache_hit"] is False
    assert session.tool_stages[1]["cache_hit"] is True
    assert session.tool_stages[1]["cache_kind"] == "normalized_tool_reuse"
    assert session.tool_stages[1]["normalized_tool_cache_hit"] is True
    assert session.tool_stages[1]["executor_repeat_cache_hit"] is False
    assert session.num_tool_cache_hits == 1
    assert session.num_normalized_tool_cache_hits == 1


def test_normalized_tool_cache_misses_on_different_arguments(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-normalized-tool-miss", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)

    agent = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_python_tool_action,
    )

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 0, "File: astropy/modeling/separable.py"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    first_messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py', start_line=1, end_line=5)\n"
                "print(result)\n```\n"
            ),
        }
    ]
    second_messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect another file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/core.py', start_line=1, end_line=5)\n"
                "print(result)\n```\n"
            ),
        }
    ]

    try:
        agent.generate_code_execution_reply(messages=first_messages)
        agent.generate_code_execution_reply(messages=second_messages)
    finally:
        reset_current_run_session(token)

    assert call_count["count"] == 2
    assert len(session.tool_stages) == 2
    assert session.tool_stages[1]["cache_hit"] is False
    assert session.num_normalized_tool_cache_hits == 0


def test_executor_repeat_cache_is_disabled_by_default(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    monkeypatch.delenv("HYPERAGENT_EXECUTOR_REPEAT_CACHE_ENABLED", raising=False)
    session = RunMetricsSession(run_id="run-executor-repeat-off", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)

    agent = GroundedUserProxyAgent(
        name="Executor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_shell_action,
    )

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 0, "exitcode: 0\nCode output:\nREADME.md"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    messages = [
        {
            "role": "user",
            "content": "Action:\n```bash\nls\n```\n",
        }
    ]

    try:
        agent.generate_code_execution_reply(messages=messages)
        agent.generate_code_execution_reply(messages=messages)
    finally:
        reset_current_run_session(token)

    assert call_count["count"] == 2
    assert len(session.tool_stages) == 2
    assert all(stage["cache_hit"] is False for stage in session.tool_stages)
    assert session.num_executor_repeat_hits == 0


def test_executor_repeat_cache_reuses_exact_shell_repeat_when_enabled(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    monkeypatch.setenv("HYPERAGENT_EXECUTOR_REPEAT_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-executor-repeat-on", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)

    agent = GroundedUserProxyAgent(
        name="Executor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_shell_action,
    )

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 0, "exitcode: 0\nCode output:\nREADME.md"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    messages = [
        {
            "role": "user",
            "content": "Action:\n```bash\nls\n```\n",
        }
    ]

    try:
        first = agent.generate_code_execution_reply(messages=messages)
        second = agent.generate_code_execution_reply(messages=messages)
    finally:
        reset_current_run_session(token)

    assert first[0] is True
    assert second[0] is True
    assert call_count["count"] == 1
    assert len(session.tool_stages) == 2
    assert session.tool_stages[1]["cache_hit"] is True
    assert session.tool_stages[1]["cache_kind"] == "executor_exact_repeat"
    assert session.tool_stages[1]["executor_repeat_cache_hit"] is True
    assert session.num_tool_cache_hits == 1
    assert session.num_executor_repeat_hits == 1


def test_executor_repeat_cache_reuses_failed_shell_repeat_when_enabled(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    monkeypatch.setenv("HYPERAGENT_EXECUTOR_REPEAT_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-executor-repeat-failed", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)

    agent = GroundedUserProxyAgent(
        name="Executor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_shell_action,
    )

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 2, "ls: cannot access 'missing': No such file or directory"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    messages = [
        {
            "role": "user",
            "content": "Action:\n```bash\nls missing\n```\n",
        }
    ]

    try:
        first = agent.generate_code_execution_reply(messages=messages)
        second = agent.generate_code_execution_reply(messages=messages)
    finally:
        reset_current_run_session(token)

    assert first[0] is True
    assert second[0] is True
    assert first[1] == second[1]
    assert call_count["count"] == 1
    assert len(session.tool_stages) == 2
    assert session.tool_stages[0]["success"] is False
    assert session.tool_stages[1]["success"] is False
    assert session.tool_stages[1]["cache_hit"] is True
    assert session.tool_stages[1]["cache_kind"] == "executor_exact_repeat"
    assert session.tool_stages[1]["executor_repeat_cache_hit"] is True
    assert session.num_tool_cache_hits == 1
    assert session.num_executor_repeat_hits == 1


def test_llm_request_provenance_distinguishes_backend_observed_and_unobserved_calls():
    session = RunMetricsSession(run_id="run-provenance", backend="local-vllm", model="test-model")

    session.record_llm_request(
        {
            "request_index": 1,
            "request_latency_s": 0.5,
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "total_tokens": 13,
            "cache_hit": False,
            "executed_on_vllm": True,
            "backend_counters_delta": {
                "vllm:request_success_total": 1.0,
                "vllm:prompt_tokens_total": 10.0,
                "vllm:generation_tokens_total": 3.0,
            },
        }
    )
    session.record_llm_request(
        {
            "request_index": 2,
            "request_latency_s": 0.01,
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "total_tokens": 13,
            "cache_hit": False,
            "executed_on_vllm": True,
            "backend_counters_delta": {
                "vllm:request_success_total": 0.0,
                "vllm:prompt_tokens_total": 0.0,
                "vllm:generation_tokens_total": 0.0,
            },
        }
    )

    assert session.llm_requests[0]["served_by_vllm"] is True
    assert session.llm_requests[0]["backend_provenance"] == "vllm"
    assert session.llm_requests[1]["served_by_vllm"] is False
    assert session.llm_requests[1]["backend_provenance"] == "not_observed_on_vllm_backend"


def test_tool_cache_and_stage_metrics_propagate_to_interpreter_thread(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-threaded-tool", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)

    agent = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_python_tool_action,
    )

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 0, "File: astropy/modeling/separable.py"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        }
    ]

    results = []

    def worker():
        results.append(agent.generate_code_execution_reply(messages=messages))
        results.append(agent.generate_code_execution_reply(messages=messages))

    try:
        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()
    finally:
        reset_current_run_session(token)

    assert results[0][0] is True
    assert results[1][0] is True
    assert results[0][1] == results[1][1]
    assert call_count["count"] == 1
    assert len(session.tool_stages) == 2
    assert session.tool_stages[0]["cache_hit"] is False
    assert session.tool_stages[0]["executed"] is True
    assert session.tool_stages[1]["cache_hit"] is True
    assert session.tool_stages[1]["executed"] is False
    assert session.num_tool_cache_hits == 1


def test_tool_stage_recording_uses_agent_bound_run_session(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    session = RunMetricsSession(run_id="run-bound-tool", backend="local-vllm", model="test-model")

    agent = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": "commandline-local"},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_python_tool_action,
    )
    agent._hyperagent_run_session = session

    call_count = {"count": 0}

    def fake_execute_code_blocks(code_blocks):
        call_count["count"] += 1
        return 0, "File: astropy/modeling/separable.py"

    monkeypatch.setattr(agent, "execute_code_blocks", fake_execute_code_blocks)
    messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        }
    ]

    first = agent.generate_code_execution_reply(messages=messages)
    second = agent.generate_code_execution_reply(messages=messages)

    assert first[0] is True
    assert second[0] is True
    assert call_count["count"] == 1
    assert len(session.tool_stages) == 2
    assert session.tool_stages[0]["cache_hit"] is False
    assert session.tool_stages[0]["executed"] is True
    assert session.tool_stages[1]["cache_hit"] is True
    assert session.tool_stages[1]["executed"] is False


def test_generate_reply_uses_grounded_executor_path(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "true")
    fake_executor = _FakeExecutor()
    monkeypatch.setattr(
        "autogen.agentchat.conversable_agent.CodeExecutorFactory.create",
        lambda config: fake_executor,
    )

    agent = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": object()},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_python_tool_action,
    )

    registered = [item["reply_func"] for item in agent._reply_func_list]
    assert GroundedUserProxyAgent._generate_code_execution_reply_using_executor in registered
    assert ConversableAgent._generate_code_execution_reply_using_executor not in registered

    session = RunMetricsSession(run_id="run-generate-reply", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)
    messages = [
        {
            "role": "user",
            "content": (
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        }
    ]

    try:
        first = agent.generate_reply(messages=messages)
        second = agent.generate_reply(messages=messages)
    finally:
        reset_current_run_session(token)

    assert first == second
    assert fake_executor.calls == 1
    assert len(session.tool_stages) == 2
    assert session.tool_stages[0]["cache_hit"] is False
    assert session.tool_stages[1]["cache_hit"] is True


def test_generate_reply_classifies_only_last_action_block(monkeypatch):
    monkeypatch.setenv("HYPERAGENT_STAGE_CACHE_ENABLED", "false")
    fake_executor = _FakeExecutor()
    monkeypatch.setattr(
        "autogen.agentchat.conversable_agent.CodeExecutorFactory.create",
        lambda config: fake_executor,
    )

    agent = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={"executor": object()},
        human_input_mode="NEVER",
        default_auto_reply="",
        executable_action_checker=_contains_python_tool_action,
    )

    session = RunMetricsSession(run_id="run-action-only", backend="local-vllm", model="test-model")
    token = set_current_run_session(session)
    messages = [
        {
            "role": "user",
            "content": (
                "Example:\n```python\n"
                "result = code_search._run(names=['separability_matrix'])\nprint(result)\n```\n\n"
                "Thought: inspect file\n"
                "Action:\n```python\n"
                "result = open_file._run(relative_file_path='astropy/modeling/separable.py')\n"
                "print(result)\n```\n"
            ),
        }
    ]

    try:
        reply = agent.generate_reply(messages=messages)
    finally:
        reset_current_run_session(token)

    assert "exitcode: 0" in reply
    assert fake_executor.calls == 1
    assert len(session.tool_stages) == 1
    assert session.tool_stages[0]["tool_signature"] == "jupyter:open_file"
