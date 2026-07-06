from types import SimpleNamespace

from hyperagent.agents.plan_seeking import _wrap_response_preparer_with_trace
from hyperagent.pilot import _collect_inner_monologue_histories


def test_response_preparer_trace_records_each_invocation():
    base_calls = []

    def base_preparer(agent, messages):
        base_calls.append(messages)
        return "prepared"

    wrapped = _wrap_response_preparer_with_trace(base_preparer)
    agent = SimpleNamespace(inner_monologue_history=[])
    messages = [{"role": "user", "content": "hello"}]

    assert wrapped(agent, messages) == "prepared"
    assert len(agent.inner_monologue_history) == 1
    assert agent.inner_monologue_history[0]["invocation_index"] == 1
    assert agent.inner_monologue_history[0]["messages"] == messages

    messages[0]["content"] = "changed"
    assert agent.inner_monologue_history[0]["messages"][0]["content"] == "hello"
    assert base_calls[0][0]["content"] == "changed"


def test_collect_inner_monologue_histories_uses_agent_names():
    system = SimpleNamespace(
        groupchat=SimpleNamespace(
            agents=[
                SimpleNamespace(name="Navigator", inner_monologue_history=[{"invocation_index": 1, "messages": []}]),
                SimpleNamespace(name="Editor", inner_monologue_history=[]),
                SimpleNamespace(name="Executor", inner_monologue_history=[{"invocation_index": 1, "messages": []}]),
                SimpleNamespace(name="Planner"),
            ]
        )
    )

    histories = _collect_inner_monologue_histories(system)

    assert set(histories) == {"navigator", "executor"}
    assert histories["navigator"][0]["invocation_index"] == 1
