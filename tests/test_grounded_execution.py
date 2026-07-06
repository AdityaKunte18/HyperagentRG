from hyperagent.agents.plan_seeking import (
    _contains_python_tool_action,
    _contains_shell_action,
    _planner_followup_action,
    _planner_can_terminate,
    _planner_requested_agent,
    _should_terminate_grounded_react_turn,
)


def test_premature_final_answer_does_not_terminate():
    messages = [{"content": "Thought: I am done.\nFinal Answer: patch applied successfully"}]

    assert not _should_terminate_grounded_react_turn(messages, _contains_python_tool_action)


def test_final_answer_after_execution_does_terminate():
    messages = [
        {"content": "exitcode: 0 (execution succeeded)\nCode output: Successfully edited the file"},
        {"content": "Thought: I now know the final answer.\nFinal Answer: The patch was applied."},
    ]

    assert _should_terminate_grounded_react_turn(messages, _contains_python_tool_action)


def test_final_answer_with_action_runs_before_termination():
    messages = [
        {
            "content": (
                "Thought: I should apply the patch.\n"
                "Action:\n```python\n"
                "patch = '''print(\"hello\")'''\n"
                "result = editor._run(relative_file_path=\"hello.py\", start_line=1, end_line=1, patch=patch)\n"
                "print(result)\n```\n"
                "Final Answer: Done."
            )
        }
    ]

    assert not _should_terminate_grounded_react_turn(messages, _contains_python_tool_action)


def test_shell_action_detection_ignores_non_action_code_blocks():
    content = "Final Answer:\n```bash\npytest -q\n```"

    assert not _contains_shell_action(content)


def test_python_action_detection_ignores_example_blocks_before_last_action():
    content = (
        "Example:\n```python\nresult = code_search._run(names=['foo'])\nprint(result)\n```\n\n"
        "Thought: inspect file\n"
        "Action:\n```python\nresult = open_file._run(relative_file_path='foo.py')\nprint(result)\n```\n"
    )

    assert _contains_python_tool_action(content)


def test_planner_requested_agent_parses_supported_interns():
    assert _planner_requested_agent("Intern Name: Codebase Editor\nSubgoal: Create hello.py") == "editor"
    assert _planner_requested_agent("Intern Name: Executor\nSubgoal: Run pytest") == "executor"
    assert _planner_requested_agent("Intern Name: (none)") is None


def test_planner_followup_action_stops_on_invalid_final_answer():
    assert _planner_followup_action("Final Answer:\nNo patch needed.") is None


def test_planner_followup_action_routes_valid_delegation():
    assert _planner_followup_action("Intern Name: Navigator\nSubgoal: Inspect file") == "navigator"


def test_planner_followup_action_routes_direct_editor_action():
    content = (
        "Thought: inspect separable code\n"
        "Action:\n```python\n"
        "result = editor._run('astropy/modeling/separable.py')\n"
        "print(result)\n```\n"
    )

    assert _planner_followup_action(content) == "editor"


def test_planner_followup_action_routes_react_action_variant():
    content = (
        "Thought: inspect separable code\n"
        "ReAct Action:\n```python\n"
        "result = open_file_gen._run(relative_file_path='astropy/modeling/separable.py', keywords=['separability_matrix'])\n"
        "print(result)\n```\n"
    )

    assert _planner_followup_action(content) == "editor"


def test_planner_followup_action_routes_direct_executor_action():
    content = (
        "Thought: run tests\n"
        "Action:\n```bash\n"
        "pytest astropy/modeling/tests/test_separable.py -q\n```\n"
    )

    assert _planner_followup_action(content) == "executor"


def test_patch_planner_cannot_terminate_without_real_patch(monkeypatch):
    monkeypatch.setattr("hyperagent.agents.plan_seeking.extract_patch", lambda repo_dir: "")

    assert not _planner_can_terminate(
        {"name": "Planner", "content": "Thought: done\nFinal Answer: completed"},
        llm_type="patch",
        repo_dir="/tmp/repo",
    )


def test_patch_planner_can_terminate_after_real_patch(monkeypatch):
    monkeypatch.setattr(
        "hyperagent.agents.plan_seeking.extract_patch",
        lambda repo_dir: "diff --git a/file.py b/file.py\n",
    )

    assert _planner_can_terminate(
        {"name": "Planner", "content": "Thought: done\nFinal Answer: completed"},
        llm_type="patch",
        repo_dir="/tmp/repo",
    )
