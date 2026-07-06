import argparse
import os
import shlex
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv


def _strtobool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _default_port_from_base_url() -> int:
    base_url = os.environ.get("HYPERAGENT_LLM_BASE_URL")
    if not base_url:
        return 5200
    parsed = urlparse(base_url)
    return parsed.port or 5200


def _optional_flag(command: list[str], flag: str, value: str | None):
    if value:
        command.extend([flag, value])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch a vLLM OpenAI-compatible API server using settings from an env file."
    )
    parser.add_argument(
        "--env-file",
        default="vllm.env",
        help="Env file to load before launching vLLM.",
    )
    parser.add_argument("--model", default=None, help="Model name or path.")
    parser.add_argument("--host", default=None, help="Host to bind.")
    parser.add_argument("--port", type=int, default=None, help="Port to bind.")
    parser.add_argument(
        "--gpu-memory-utilization",
        default=None,
        help="vLLM GPU memory utilization fraction.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help="Maximum model context length for the server.",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=None,
        help="Tensor parallel size.",
    )
    parser.add_argument("--dtype", default=None, help="Override vLLM dtype.")
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable --trust-remote-code for vLLM.",
    )
    parser.add_argument(
        "--no-trust-remote-code",
        action="store_true",
        help="Disable --trust-remote-code even if the env file enables it.",
    )
    parser.add_argument(
        "--extra-args",
        default="",
        help="Extra raw arguments appended to the vLLM command.",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    env_file = Path(args.env_file)
    if env_file.exists():
        load_dotenv(env_file, override=True)
    else:
        print(f"Env file {env_file} not found. Using current shell environment.")

    model = args.model or os.environ.get("VLLM_MODEL") or os.environ.get("HYPERAGENT_LLM_MODEL")
    if not model:
        raise RuntimeError(
            "No model configured. Set HYPERAGENT_LLM_MODEL or VLLM_MODEL in the env file, "
            "or pass --model."
        )

    host = args.host or os.environ.get("VLLM_HOST", "0.0.0.0")
    port = args.port or int(
        os.environ.get("VLLM_API_PORT", os.environ.get("VLLM_PORT", _default_port_from_base_url()))
    )
    gpu_memory_utilization = args.gpu_memory_utilization or os.environ.get(
        "VLLM_GPU_MEMORY_UTILIZATION", "0.9"
    )
    max_model_len = args.max_model_len or int(
        os.environ.get(
            "VLLM_MAX_MODEL_LEN",
            os.environ.get("HYPERAGENT_LLM_MAX_CONTEXT", "3072"),
        )
    )
    tensor_parallel_size = args.tensor_parallel_size or os.environ.get("VLLM_TENSOR_PARALLEL_SIZE")
    dtype = args.dtype or os.environ.get("VLLM_DTYPE")

    trust_remote_code = not args.no_trust_remote_code and (
        args.trust_remote_code or _strtobool(os.environ.get("VLLM_TRUST_REMOTE_CODE"), default=False)
    )

    command = [
        "python",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model,
        "--host",
        host,
        "--port",
        str(port),
        "--gpu-memory-utilization",
        str(gpu_memory_utilization),
        "--max-model-len",
        str(max_model_len),
    ]

    if trust_remote_code:
        command.append("--trust-remote-code")
    if tensor_parallel_size:
        command.extend(["--tensor-parallel-size", str(tensor_parallel_size)])
    _optional_flag(command, "--dtype", dtype)

    extra_args = args.extra_args or os.environ.get("VLLM_EXTRA_ARGS", "")
    if extra_args:
        command.extend(shlex.split(extra_args))

    print("Launching vLLM with command:")
    print(" ".join(shlex.quote(part) for part in command))

    child_env = os.environ.copy()
    # vLLM 0.5.x derives VLLM_RPC_PORT from VLLM_PORT internally. Keep the API
    # port on the CLI and avoid exporting VLLM_PORT to the subprocess.
    child_env.pop("VLLM_PORT", None)
    subprocess.run(command, check=True, env=child_env)


if __name__ == "__main__":
    main()
