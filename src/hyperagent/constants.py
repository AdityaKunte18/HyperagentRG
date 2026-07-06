import os

DEFAULT_GH_TOKEN = os.environ.get("GITHUB_TOKEN", None)
DEFAULT_DEVICES = "0"
DEFAULT_CLONE_DIR = "data/repos"
SEMANTIC_CODE_SEARCH_DB_PATH = "/tmp/semantic_code_search_hyperagent/"
ZOEKT_CODE_SEARCH_INDEX_PATH = "/tmp/zoekt_code_search_hyperagent/"
DEFAULT_PATCHES_DIR = "/tmp/hyperagent/patches"
DEFAULT_WORKDIR_CLI = "/tmp/hyperagent/"
DEFAULT_PLANNER_TYPE = "static"
DEFAULT_VLLM_PORT = 5200
DEFAULT_LANGUAGE = "python"
DEFAULT_VERBOSE_LEVEL = 1
DEFAULT_TRAJECTORIES_PATH = "/datadrive5/huypn16/HyperAgent/data/agent_trajectories/nav"
DO_NOT_SUMMARIZED_KEYS = ["python", "code_snippet"]


def get_default_local_llm_base_url():
    return os.environ.get(
        "HYPERAGENT_LLM_BASE_URL",
        f"http://localhost:{DEFAULT_VLLM_PORT}/v1",
    )


def get_default_local_llm_model():
    return os.environ.get("HYPERAGENT_LLM_MODEL")


def get_default_local_llm_api_key():
    return os.environ.get("HYPERAGENT_LLM_API_KEY", "EMPTY")


def get_default_openai_model():
    return os.environ.get("OPENAI_MODEL")


def get_default_openai_base_url():
    return os.environ.get("OPENAI_BASE_URL")


DEFAULT_LOCAL_LLM_BASE_URL = get_default_local_llm_base_url()
DEFAULT_LOCAL_LLM_MODEL = get_default_local_llm_model()
DEFAULT_LOCAL_LLM_API_KEY = get_default_local_llm_api_key()
DEFAULT_OPENAI_MODEL = get_default_openai_model()
DEFAULT_OPENAI_BASE_URL = get_default_openai_base_url()


def _build_openai_compatible_config(model: str, base_url: str, api_key: str):
    return [{
        "model": model,
        "api_key": api_key,
        "base_url": base_url,
        "api_type": "openai",
    }]


def get_backend_name_from_llm_configs(llm_configs):
    return llm_configs.get("name", "hyperagent")


def get_model_name_from_llm_configs(llm_configs):
    for role in ("plan", "edit", "nav", "exec"):
        config_list = llm_configs.get(role) or []
        if config_list and config_list[0].get("model"):
            return config_list[0]["model"]
    return None


def detect_configured_llm_backend():
    if get_default_local_llm_model():
        return "vllm"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    return None


def build_default_llm_configs(provider: str = "auto"):
    normalized_provider = (provider or "auto").lower()
    if normalized_provider == "auto":
        normalized_provider = detect_configured_llm_backend() or "claude"

    if normalized_provider == "vllm":
        local_model = get_default_local_llm_model()
        if not local_model:
            raise RuntimeError(
                "HYPERAGENT_LLM_MODEL is required to use the local vLLM backend. "
                "Point it at the model name exposed by your vLLM OpenAI-compatible server."
            )
        local_config = _build_openai_compatible_config(
            model=local_model,
            base_url=get_default_local_llm_base_url(),
            api_key=get_default_local_llm_api_key(),
        )
        return {
            "name": "local-vllm",
            "nav": local_config,
            "edit": local_config,
            "exec": local_config,
            "plan": local_config,
            "type": "patch",
        }

    if normalized_provider == "openai":
        openai_api_key = os.environ.get("OPENAI_API_KEY")
        openai_model = get_default_openai_model()
        if not openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is required to use the OpenAI backend."
            )
        if not openai_model:
            raise RuntimeError(
                "OPENAI_API_KEY is set, but OPENAI_MODEL is missing. "
                "Set OPENAI_MODEL to the OpenAI chat model you want to evaluate."
            )

        openai_config = _build_openai_compatible_config(
            model=openai_model,
            base_url=get_default_openai_base_url(),
            api_key=openai_api_key,
        )
        return {
            "name": "openai",
            "nav": openai_config,
            "edit": openai_config,
            "exec": openai_config,
            "plan": openai_config,
            "type": "patch",
        }

    if normalized_provider not in {"claude", "anthropic"}:
        raise ValueError(
            f"Unsupported provider '{provider}'. Expected one of auto, vllm, openai, claude."
        )

    return {
            "name": "claude",
            "nav": [{
                "model": "claude-3-haiku-20240307",
                "api_key": os.environ.get("ANTHROPIC_API_KEY"),
                "stop_sequences": ["\nObservation:"],
                "base_url": "https://api.anthropic.com",
                "api_type": "anthropic",
            }],
            "edit": [{
                "model": "claude-3-5-sonnet-20240620",
                "api_key": os.environ.get("ANTHROPIC_API_KEY"),
                "stop_sequences": ["\nObservation:"],
                "price": [0.003, 0.015],
                "base_url": "https://api.anthropic.com",
                "api_type": "anthropic",
            }],
            "exec": [{
                "model": "claude-3-5-sonnet-20240620",
                "api_type": os.environ.get("ANTHROPIC_API_KEY"),
                "stop_sequences": ["\nObservation:"],
                "price": [0.003, 0.015],
                "base_url": "https://api.anthropic.com",
                "api_type": "anthropic",
            }],
            "plan": [{
                "model": "claude-3-5-sonnet-20240620",
                "api_type": os.environ.get("ANTHROPIC_API_KEY"),
                "price": [0.003, 0.015],
                "base_url": "https://api.anthropic.com",
                "api_type": "anthropic",
            }],
            "type": "patch"
        }


DEFAULT_LLM_CONFIGS = build_default_llm_configs()
DEFAULT_IMAGE_NAME = "python:3-slim"
D4J_FOLDER = "/datadrive5/huypn16/defects4j"
