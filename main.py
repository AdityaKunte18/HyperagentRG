import logging
import os
from argparse import ArgumentParser

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - optional convenience import
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv()

from hyperagent import HyperAgent
from hyperagent.constants import (
    DEFAULT_OPENAI_BASE_URL,
    _build_openai_compatible_config,
    build_default_llm_configs,
)


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.getLogger("hyperagent").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def _expand_path(path: str | None) -> str | None:
    if path is None:
        return None
    return os.path.abspath(os.path.expanduser(path))


def _build_openai_llm_configs():
    api_key = os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("OPENAI_MODEL")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your shell or .env before "
            "running main.py."
        )
    if not model:
        raise RuntimeError(
            "OPENAI_MODEL is not set. Add it to your shell or .env before "
            "running main.py."
        )

    openai_config = _build_openai_compatible_config(
        model=model,
        base_url=DEFAULT_OPENAI_BASE_URL,
        api_key=api_key,
    )
    return {
        "name": "openai",
        "nav": openai_config,
        "edit": openai_config,
        "exec": openai_config,
        "plan": openai_config,
        "type": "patch",
    }


def parse_args():
    parser = ArgumentParser(description="Run HyperAgent on a local repo or GitHub repo.")
    parser.add_argument("--repo", type=str, required=True, help="Local repo path or GitHub URL.")
    parser.add_argument("--commit", type=str, default="", help="Commit hash for remote repos.")
    parser.add_argument("--language", type=str, default="python")
    parser.add_argument(
        "--clone_dir",
        type=str,
        default="~/Desktop",
        help="Directory where remote repositories should be cloned.",
    )
    parser.add_argument(
        "--save_trajectories_path",
        type=str,
        default="~/Desktop/hyperagent_runs",
        help="Directory where run artifacts should be saved.",
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "vllm", "auto"],
        default="openai",
        help="LLM backend to use for this quick-test entrypoint.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="How to add new memory efficient fine-tuning technique to the project?",
    )
    parser.add_argument(
        "--admin_human_input_mode",
        type=str,
        choices=["ALWAYS", "NEVER", "TERMINATE"],
        default="NEVER",
        help="Whether the Admin proxy should pause for manual input.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logger.info("Start!")
    args = parse_args()

    clone_dir = _expand_path(args.clone_dir)
    save_trajectories_path = _expand_path(args.save_trajectories_path)
    llm_configs = _build_openai_llm_configs() if args.provider == "openai" else build_default_llm_configs(provider=args.provider)

    pilot = HyperAgent(
        args.repo,
        commit=args.commit,
        language=args.language,
        clone_dir=clone_dir,
        save_trajectories_path=save_trajectories_path,
        llm_configs=llm_configs,
        admin_human_input_mode=args.admin_human_input_mode,
    )
    logger.info("Setup done!")

    result = pilot.query_codebase(args.prompt)
    summary = getattr(result, "summary", None)
    print(summary if summary else result)
