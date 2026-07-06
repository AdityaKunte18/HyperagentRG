from argparse import ArgumentParser
import asyncio
from copy import deepcopy
from datetime import datetime
import inspect
import json
import os
from pathlib import Path
import signal
import time

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:
    def load_dotenv(*args, **kwargs):
        return False


load_dotenv("vllm.env")


def _set_env_if_provided(key, value):
    if value is not None:
        os.environ[key] = value


def apply_backend_overrides(provider, model=None, base_url=None, api_key=None):
    normalized_provider = (provider or "auto").lower()
    if normalized_provider == "openai":
        _set_env_if_provided("OPENAI_MODEL", model)
        _set_env_if_provided("OPENAI_BASE_URL", base_url)
        _set_env_if_provided("OPENAI_API_KEY", api_key)
        return

    if normalized_provider == "vllm":
        _set_env_if_provided("HYPERAGENT_LLM_MODEL", model)
        _set_env_if_provided("HYPERAGENT_LLM_BASE_URL", base_url)
        _set_env_if_provided("HYPERAGENT_LLM_API_KEY", api_key)
        return

    if any(value is not None for value in (model, base_url, api_key)):
        raise RuntimeError(
            "Use --provider openai or --provider vllm when passing --model, --base-url, or --api-key."
        )


def resolve_model_nick_name(requested_name, llm_configs):
    if requested_name:
        return requested_name
    return get_backend_name_from_llm_configs(llm_configs)


def build_default_llm_configs(provider="auto"):
    from hyperagent.constants import build_default_llm_configs as _build_default_llm_configs

    return _build_default_llm_configs(provider=provider)


def get_backend_name_from_llm_configs(llm_configs):
    return llm_configs.get("name", "hyperagent")


def get_model_name_from_llm_configs(llm_configs):
    for role in ("plan", "edit", "nav", "exec"):
        config_list = llm_configs.get(role) or []
        if config_list and config_list[0].get("model"):
            return config_list[0]["model"]
    return None


def disable_autogen_response_cache(llm_configs):
    """Disable AutoGen's legacy disk response cache for SWE-bench runs."""
    updated = deepcopy(llm_configs)
    for role in ("nav", "edit", "exec", "plan"):
        config_list = updated.get(role)
        if not isinstance(config_list, list):
            continue
        for config in config_list:
            if isinstance(config, dict):
                config["cache_seed"] = None
    return updated


def _sanitize_path_component(value):
    return "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in (value or "run")
    )


def build_run_id(instance_id, timestamp=None):
    run_timestamp = timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_instance_id = _sanitize_path_component(instance_id)
    return f"run_{run_timestamp}__{safe_instance_id}"


def create_run_dir(base_logdir, instance_id, run_id=None):
    resolved_run_id = run_id or build_run_id(instance_id)
    run_dir = Path(base_logdir) / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir, resolved_run_id


class RunLimitExceeded(RuntimeError):
    pass


def run_with_timeout(fn, timeout_seconds):
    if timeout_seconds is None:
        return fn()
    if timeout_seconds <= 0:
        raise RunLimitExceeded("Time limit exceeded before the next attempt could start.")

    def _handle_timeout(signum, frame):
        raise RunLimitExceeded(f"Time limit of {timeout_seconds:.2f}s exceeded.")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def write_run_summary(run_dir, summary):
    summary_path = Path(run_dir) / "run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def _iter_agent_tree(root_agent):
    seen = set()
    stack = [root_agent]
    while stack:
        agent = stack.pop()
        if agent is None:
            continue
        agent_id = id(agent)
        if agent_id in seen:
            continue
        seen.add(agent_id)
        yield agent

        groupchat = getattr(agent, "groupchat", None)
        if groupchat is not None:
            stack.extend(getattr(groupchat, "agents", []) or [])

        chat_manager = getattr(agent, "chat_manager", None)
        if chat_manager is not None:
            stack.append(chat_manager)


def _await_if_needed(result):
    if inspect.isawaitable(result):
        try:
            return asyncio.run(result)
        except RuntimeError:
            return None
    return result


def _close_resource(resource):
    for method_name in ("shutdown", "stop", "close", "cleanup", "_cleanup"):
        method = getattr(resource, method_name, None)
        if callable(method):
            try:
                _await_if_needed(method())
                return method_name
            except Exception:
                continue
    return None


def close_hyperagent(pilot):
    if pilot is None:
        return []

    closed = []
    seen_resources = set()
    roots = [getattr(pilot, "system", None), getattr(pilot, "user_proxy", None)]

    for root in roots:
        for agent in _iter_agent_tree(root):
            executor = getattr(agent, "_code_executor", None)
            if executor is None:
                execution_config = getattr(agent, "_code_execution_config", None)
                if isinstance(execution_config, dict):
                    executor = execution_config.get("executor")

            if executor is None:
                continue

            executor_id = id(executor)
            if executor_id in seen_resources:
                continue
            seen_resources.add(executor_id)

            closed_via = _close_resource(executor)
            if closed_via is not None:
                closed.append(
                    {
                        "resource_type": executor.__class__.__name__,
                        "closed_via": closed_via,
                    }
                )

    return closed

def get_args():
    parser = ArgumentParser()
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--instance_id", type=str, default="astropy__astropy-12907")
    parser.add_argument("--output_folder", type=str, default="outputs/")
    parser.add_argument("--model_nick_name", type=str, default=None)
    parser.add_argument("--max_workers", type=int, default=1)
    parser.add_argument("--force_rebuild", action="store_true")
    parser.add_argument(
        "--provider",
        type=str,
        choices=["auto", "openai", "vllm", "claude"],
        default="auto",
        help="Backend to use. 'auto' prefers HYPERAGENT_LLM_MODEL (vLLM) over OpenAI env.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name to use for the selected backend.",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="OpenAI-compatible base URL for the selected backend.",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="API key for the selected backend. Use EMPTY for most local vLLM servers.",
    )
    parser.add_argument(
        "--time-limit-seconds",
        type=float,
        default=600.0,
        help="Maximum wall-clock time HyperAgent may spend on this input before exiting as limit exceeded.",
    )
    return parser.parse_args()

def main():
    from hyperagent import HyperAgent
    from hyperagent.tasks.github_issue_resolve import SWEBench

    args = get_args()
    apply_backend_overrides(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        api_key=args.api_key,
    )
    os.makedirs("data/repos", exist_ok=True)

    config = disable_autogen_response_cache(
        build_default_llm_configs(provider=args.provider)
    )
    backend_name = get_backend_name_from_llm_configs(config)
    model_name = get_model_name_from_llm_configs(config)
    if not model_name:
        raise RuntimeError("Unable to determine the model name from the configured backend.")

    run_dir, run_id = create_run_dir(
        "results/swe_bench",
        args.instance_id,
    )

    task = SWEBench(
        logdir=str(run_dir.parent),
        split=args.split,
        instance_id=args.instance_id,
        max_workers=args.max_workers,
        force_rebuild=args.force_rebuild,
    )
    if len(task) != 1:
        raise RuntimeError(
            f"Expected exactly one SWE-bench instance for {args.instance_id}, found {len(task)}."
        )

    idx = 0
    repo_link, commit, instance_id, image_name = task[idx]
    success = False
    patch = ""
    pilot = None
    timed_out = False
    started_at = datetime.now().isoformat()

    write_run_summary(
        run_dir,
        {
            "run_id": run_id,
            "instance_id": instance_id,
            "backend": backend_name,
            "model": model_name,
            "time_limit_seconds": args.time_limit_seconds,
            "started_at": started_at,
            "ended_at": None,
            "status": "running",
            "patch_generated": False,
        },
    )

    pilot = HyperAgent(
        repo_path=repo_link,
        commit=commit,
        language="python",
        clone_dir="data/repos",
        llm_configs=config,
        image_name=image_name,
        save_trajectories_path=str(run_dir.parent),
        admin_human_input_mode="NEVER",
        verbose=1,
        instance_id=instance_id,
    )

    try:
        patch = run_with_timeout(
            lambda: task.run(pilot, idx, run_id=run_id),
            args.time_limit_seconds,
        )
    except RunLimitExceeded:
        patch = ""
        timed_out = True
    except Exception as e:
        print(e)
        patch = ""
    finally:
        close_hyperagent(pilot)

    success = len(patch) > 0

    ended_at = datetime.now().isoformat()
    if success:
        final_status = "patch_generated"
    elif timed_out:
        final_status = "limit_exceeded"
    else:
        final_status = "no_patch_generated"

    write_run_summary(
        run_dir,
        {
            "run_id": run_id,
            "instance_id": instance_id,
            "backend": backend_name,
            "model": model_name,
            "time_limit_seconds": args.time_limit_seconds,
            "started_at": started_at,
            "ended_at": ended_at,
            "status": final_status,
            "patch_generated": success,
            "timed_out": timed_out,
        },
    )

    if not success:
        print(f"Using backend: {backend_name}")
        print(f"Using model: {model_name}")
        print(f"Artifacts saved under {run_dir} (run id: {run_id})")
        if timed_out:
            print(
                f"Time limit of {args.time_limit_seconds:.2f}s exceeded for {instance_id} "
                "without generating a repository patch."
            )
            raise SystemExit(124)
        print(f"No repository patch was generated for {instance_id}.")
        raise SystemExit(1)

    output_dict = {}

    output_dict["model_patch"] = patch
    output_dict["instance_id"] = instance_id
    output_dict["model_name_or_path"] = model_name

    os.makedirs(args.output_folder, exist_ok=True)
    output_name = resolve_model_nick_name(args.model_nick_name, config)
    output_file = os.path.join(args.output_folder, f"{output_name}.jsonl")
    with open(output_file, "a+", encoding="utf-8") as f:
        json.dump(output_dict, f)
        f.write("\n")

    print(f"Using backend: {backend_name}")
    print(f"Using model: {model_name}")
    print(f"Artifacts saved under {run_dir} (run id: {run_id})")
    print(f"Saved prediction to {output_file}")

if __name__ == "__main__":
    main()
