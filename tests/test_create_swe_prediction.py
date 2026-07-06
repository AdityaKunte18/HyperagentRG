import json

from scripts.create_swe_prediction import build_prediction, write_prediction_file


def test_build_prediction_reads_patch(tmp_path):
    patch_file = tmp_path / "diff.patch"
    patch_file.write_text("diff --git a/file.py b/file.py\n", encoding="utf-8")

    prediction = build_prediction(
        instance_id="astropy__astropy-12907",
        model_name="local-vllm",
        patch_path=str(patch_file),
    )

    assert prediction["instance_id"] == "astropy__astropy-12907"
    assert prediction["model_name_or_path"] == "local-vllm"
    assert prediction["model_patch"] == "diff --git a/file.py b/file.py\n"


def test_write_prediction_file_supports_jsonl(tmp_path):
    prediction = {
        "instance_id": "astropy__astropy-12907",
        "model_patch": "patch",
        "model_name_or_path": "local-vllm",
    }

    output_file = write_prediction_file(str(tmp_path / "predictions.jsonl"), prediction)

    lines = output_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == prediction


def test_write_prediction_file_supports_json(tmp_path):
    prediction = {
        "instance_id": "astropy__astropy-12907",
        "model_patch": "patch",
        "model_name_or_path": "local-vllm",
    }

    output_file = write_prediction_file(str(tmp_path / "predictions.json"), prediction)

    assert json.loads(output_file.read_text(encoding="utf-8")) == [prediction]
