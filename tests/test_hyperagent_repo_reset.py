import subprocess
from pathlib import Path

from hyperagent.pilot import HyperAgent


def _git(args, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _build_repo(tmp_path: Path):
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    _git(["init"], repo_dir)
    _git(["config", "user.name", "HyperAgent Tests"], repo_dir)
    _git(["config", "user.email", "tests@example.com"], repo_dir)
    tracked_file = repo_dir / "tracked.txt"
    tracked_file.write_text("original\n", encoding="utf-8")
    _git(["add", "tracked.txt"], repo_dir)
    _git(["commit", "-m", "initial"], repo_dir)
    commit = _git(["rev-parse", "HEAD"], repo_dir)
    return repo_dir, tracked_file, commit


def test_reset_repo_to_original_checkout_resets_remote_clone(tmp_path):
    repo_dir, tracked_file, commit = _build_repo(tmp_path)
    tracked_file.write_text("modified\n", encoding="utf-8")
    (repo_dir / "leftover.patch").write_text("diff --git a/x b/x\n", encoding="utf-8")

    pilot = HyperAgent.__new__(HyperAgent)
    pilot.repo_dir = str(repo_dir)
    pilot._is_local_repo = False
    pilot._reset_commit = commit

    pilot._reset_repo_to_original_checkout()

    assert tracked_file.read_text(encoding="utf-8") == "original\n"
    assert not (repo_dir / "leftover.patch").exists()
    assert _git(["status", "--short"], repo_dir) == ""


def test_reset_repo_to_original_checkout_skips_local_repo(tmp_path):
    repo_dir, tracked_file, commit = _build_repo(tmp_path)
    tracked_file.write_text("modified\n", encoding="utf-8")
    leftover = repo_dir / "leftover.patch"
    leftover.write_text("diff --git a/x b/x\n", encoding="utf-8")

    pilot = HyperAgent.__new__(HyperAgent)
    pilot.repo_dir = str(repo_dir)
    pilot._is_local_repo = True
    pilot._reset_commit = commit

    pilot._reset_repo_to_original_checkout()

    assert tracked_file.read_text(encoding="utf-8") == "modified\n"
    assert leftover.exists()


def test_bind_run_session_propagates_to_nested_agent_tree():
    class FakeGroupChat:
        def __init__(self, agents):
            self.agents = agents

    class FakeAgent:
        def __init__(self, groupchat=None, chat_manager=None):
            self.groupchat = groupchat
            self.chat_manager = chat_manager

    inner = FakeAgent()
    manager = FakeAgent(groupchat=FakeGroupChat([inner]))
    root = FakeAgent(groupchat=FakeGroupChat([manager]))
    user_proxy = FakeAgent()

    pilot = HyperAgent.__new__(HyperAgent)
    pilot.system = root
    pilot.user_proxy = user_proxy

    session = object()
    bound = pilot._bind_run_session(session)

    assert root._hyperagent_run_session is session
    assert manager._hyperagent_run_session is session
    assert inner._hyperagent_run_session is session
    assert user_proxy._hyperagent_run_session is session

    pilot._clear_run_session_bindings(bound)

    assert not hasattr(root, "_hyperagent_run_session")
    assert not hasattr(manager, "_hyperagent_run_session")
    assert not hasattr(inner, "_hyperagent_run_session")
    assert not hasattr(user_proxy, "_hyperagent_run_session")


def test_summarize_run_status_marks_incomplete_planner_final_answer_without_patch(tmp_path):
    repo_dir, tracked_file, commit = _build_repo(tmp_path)

    class FakeGroupChat:
        def __init__(self, messages, max_round):
            self.messages = messages
            self.max_round = max_round

    class FakeSystem:
        def __init__(self, groupchat):
            self.groupchat = groupchat

    messages = [
        {"name": "Planner", "content": "Final Answer:\nThe code is already correct.", "role": "user"}
    ]

    pilot = HyperAgent.__new__(HyperAgent)
    pilot.repo_dir = str(repo_dir)
    pilot.system = FakeSystem(FakeGroupChat(messages, max_round=20))
    pilot.llm_configs = {"type": "patch"}

    status = pilot._summarize_run_status()

    assert status["completed"] is False
    assert status["termination_reason"] == "planner_final_answer_without_patch"
    assert status["patch_present"] is False
    assert status["groupchat_message_count"] == 1


def test_save_run_artifacts_writes_placeholder_patch_when_repo_is_clean(tmp_path):
    repo_dir, _, _ = _build_repo(tmp_path)
    run_root = tmp_path / "runs"

    class FakeGroupChat:
        def __init__(self, messages, max_round):
            self.messages = messages
            self.max_round = max_round
            self.agents = []

    class FakeSystem:
        def __init__(self, groupchat):
            self.groupchat = groupchat

    messages = [
        {"name": "Planner", "content": "Final Answer:\nTry updating separability_matrix.", "role": "user"}
    ]

    pilot = HyperAgent.__new__(HyperAgent)
    pilot.repo_dir = str(repo_dir)
    pilot.save_trajectories_path = str(run_root)
    pilot.system = FakeSystem(FakeGroupChat(messages, max_round=20))
    pilot.instance_id = "astropy__astropy-12907"
    pilot._last_run_status = {
        "completed": False,
        "termination_reason": "planner_final_answer_without_patch",
        "patch_present": False,
        "patch_length_chars": 0,
        "changed_files_count": 0,
        "groupchat_message_count": 1,
        "groupchat_max_round": 20,
        "last_message_name": "Planner",
    }

    pilot._save_run_artifacts(
        "query",
        {"summary": "summary", "chat_history": []},
        run_id="run123",
    )

    patch = (run_root / "run123" / "diff.patch").read_text(encoding="utf-8")
    assert "diff --git a/hyperagent_attempt.md b/hyperagent_attempt.md" in patch
    assert "+# HyperAgent Attempt" in patch
