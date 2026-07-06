import argparse
import json
from pathlib import Path


def build_prediction(instance_id: str, model_name: str, patch_path: str) -> dict:
    patch_file = Path(patch_path)
    if not patch_file.is_file():
        raise FileNotFoundError(f"Patch file not found: {patch_file}")

    return {
        "instance_id": instance_id,
        "model_patch": patch_file.read_text(encoding="utf-8"),
        "model_name_or_path": model_name,
    }


def write_prediction_file(output_path: str, prediction: dict) -> Path:
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if output_file.suffix == ".jsonl":
        output_file.write_text(json.dumps(prediction) + "\n", encoding="utf-8")
        return output_file

    if output_file.suffix == ".json":
        output_file.write_text(json.dumps([prediction], indent=2) + "\n", encoding="utf-8")
        return output_file

    raise ValueError("Output path must end with .jsonl or .json")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a SWE-bench evaluation predictions file from a diff patch."
    )
    parser.add_argument(
        "--patch-path",
        required=True,
        help="Path to the generated diff.patch file.",
    )
    parser.add_argument(
        "--instance-id",
        required=True,
        help="SWE-bench instance id, for example astropy__astropy-12907.",
    )
    parser.add_argument(
        "--model-name",
        required=True,
        help="Model name to record in the prediction file.",
    )
    parser.add_argument(
        "--output-path",
        required=True,
        help="Destination .jsonl or .json file for the prediction.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    prediction = build_prediction(
        instance_id=args.instance_id,
        model_name=args.model_name,
        patch_path=args.patch_path,
    )
    output_file = write_prediction_file(args.output_path, prediction)
    print(f"Wrote prediction file to {output_file}")


if __name__ == "__main__":
    main()
