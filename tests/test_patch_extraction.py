import subprocess

from hyperagent.utils import extract_patch


def test_extract_patch_includes_untracked_files(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True, text=True)
    subprocess.run(["git", "config", "user.name", "HyperAgent Tests"], cwd=tmp_path, check=True, capture_output=True, text=True)
    subprocess.run(["git", "config", "user.email", "tests@example.com"], cwd=tmp_path, check=True, capture_output=True, text=True)

    tracked = tmp_path / "tracked.py"
    tracked.write_text("value = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.py"], cwd=tmp_path, check=True, capture_output=True, text=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=tmp_path, check=True, capture_output=True, text=True)

    new_file = tmp_path / "hello_world.py"
    new_file.write_text("def fib(n):\n    return n\n", encoding="utf-8")

    patch = extract_patch(str(tmp_path))

    assert "diff --git" in patch
    assert "hello_world.py" in patch
    assert "+def fib(n):" in patch
