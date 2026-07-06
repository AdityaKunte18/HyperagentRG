from types import SimpleNamespace

from hyperagent.tools.gen_tools import EditorTool


def _successful_run(*args, **kwargs):
    return SimpleNamespace(returncode=0, stdout="", stderr="")


def test_editor_updates_existing_file_without_truncating(tmp_path, monkeypatch):
    monkeypatch.setattr("hyperagent.tools.gen_tools.subprocess.run", _successful_run)

    sample = tmp_path / "sample.py"
    sample.write_text("first = 1\nsecond = 2\n", encoding="utf-8")

    tool = EditorTool(str(tmp_path), language="python")
    result = tool._run(
        relative_file_path="sample.py",
        start_line=2,
        end_line=2,
        patch="second = 3",
    )

    assert "Successfully edited the file sample.py" in result
    assert sample.read_text(encoding="utf-8") == "first = 1\nsecond = 3\n"


def test_editor_can_create_new_file(tmp_path, monkeypatch):
    monkeypatch.setattr("hyperagent.tools.gen_tools.subprocess.run", _successful_run)

    tool = EditorTool(str(tmp_path), language="python")
    result = tool._run(
        relative_file_path="hello_world.py",
        start_line=1,
        end_line=1,
        patch="print('hello world')",
    )

    created = tmp_path / "hello_world.py"
    assert "Successfully edited the file hello_world.py" in result
    assert created.read_text(encoding="utf-8") == "print('hello world')\n"
