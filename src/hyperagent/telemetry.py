import ast
import contextlib
import contextvars
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Optional
from urllib.parse import urlparse, urlunparse

import requests


READ_ONLY_TOOL_NAMES = {
    "code_search",
    "go_to_def",
    "find_all_refs",
    "get_all_symbols",
    "get_folder_structure",
    "open_file",
    "find_file",
    "open_file_gen",
}

PYTHON_ACTION_LANGUAGES = {"python", "py", "python3"}
SHELL_ACTION_LANGUAGES = {"bash", "sh", "shell"}
NORMALIZED_CACHE_KEY_VERSION = 3
_WHITESPACE_RE = re.compile(r"\s+")
_TOOL_CALL_WITH_ARGS_RE = re.compile(r"\b([A-Za-z_]\w*)\._run\s*\((.*)\)\s*$")
_INTERN_PATTERN = re.compile(r"^Intern Name:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
_SUBGOAL_PATTERN = re.compile(r"^Subgoal:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
_PROMETHEUS_SAMPLE_PATTERN = re.compile(
    r"^(?P<name>[^{\s]+)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[-+eE0-9.]+)\s*$"
)
_FENCED_CODE_BLOCK_PATTERN = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)
_RUN_SESSION = contextvars.ContextVar("hyperagent_run_session", default=None)
_ACTIVE_AGENT_SCOPE = contextvars.ContextVar("hyperagent_active_agent_scope", default=None)
_FALLBACK_CONTEXT_LOCK = threading.RLock()
_RUN_SESSION_FALLBACK_STACK = []
_ACTIVE_AGENT_SCOPE_FALLBACK_STACK = []
_VLLM_METRIC_ALIASES = {
    "vllm:prompt_tokens_total": (
        "vllm:prompt_tokens_total",
        "vllm_prompt_tokens_total",
        "vllm:prompt_tokens",
        "vllm_prompt_tokens",
    ),
    "vllm:generation_tokens_total": (
        "vllm:generation_tokens_total",
        "vllm_generation_tokens_total",
        "vllm:generation_tokens",
        "vllm_generation_tokens",
    ),
    "vllm:request_success_total": (
        "vllm:request_success_total",
        "vllm_request_success_total",
        "vllm:request_success",
        "vllm_request_success",
    ),
    "vllm:prefix_cache_queries": (
        "vllm:prefix_cache_queries",
        "vllm_prefix_cache_queries",
    ),
    "vllm:prefix_cache_hits": (
        "vllm:prefix_cache_hits",
        "vllm_prefix_cache_hits",
    ),
    "vllm:external_prefix_cache_queries": (
        "vllm:external_prefix_cache_queries",
        "vllm_external_prefix_cache_queries",
    ),
    "vllm:external_prefix_cache_hits": (
        "vllm:external_prefix_cache_hits",
        "vllm_external_prefix_cache_hits",
    ),
    "vllm:prompt_tokens_cached": (
        "vllm:prompt_tokens_cached",
        "vllm_prompt_tokens_cached",
    ),
}
_VLLM_BACKEND_SIGNAL_METRICS = (
    "vllm:request_success_total",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
)


@dataclass(frozen=True)
class _FallbackContextToken:
    context_token: Any
    marker: object


def _push_fallback(stack, value):
    marker = object()
    with _FALLBACK_CONTEXT_LOCK:
        stack.append((marker, value))
    return marker


def _pop_fallback(stack, marker):
    with _FALLBACK_CONTEXT_LOCK:
        for index in range(len(stack) - 1, -1, -1):
            if stack[index][0] is marker:
                stack.pop(index)
                break


def _peek_fallback(stack):
    with _FALLBACK_CONTEXT_LOCK:
        if not stack:
            return None
        return stack[-1][1]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _env_flag(name: str, default: bool = False) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError:
        return default


def normalize_text(text: Any) -> str:
    if text is None:
        return ""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False, sort_keys=True, default=str)
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    return "\n".join(line.rstrip() for line in lines).strip()


def normalize_space(text: Any) -> str:
    return _WHITESPACE_RE.sub(" ", normalize_text(text)).strip()


def normalize_subgoal(subgoal: Any) -> str:
    return normalize_space(subgoal)


def normalize_tool_name(tool_name: Any) -> str:
    return normalize_space(tool_name).lower()


def normalize_action_code(code: Any) -> str:
    normalized_lines = [normalize_space(line) for line in normalize_text(code).splitlines()]
    return "\n".join(line for line in normalized_lines if line)


def normalize_python_call_args(args: str) -> str:
    try:
        parsed = ast.parse(f"_cached_call({args})", mode="eval")
    except SyntaxError:
        return normalize_space(args)

    call = parsed.body
    if not isinstance(call, ast.Call):
        return normalize_space(args)

    parts = [ast.unparse(argument) for argument in call.args]
    for keyword in call.keywords:
        if keyword.arg is None:
            parts.append(f"**{ast.unparse(keyword.value)}")
        else:
            parts.append(f"{keyword.arg}={ast.unparse(keyword.value)}")
    return ", ".join(parts)


def stable_json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def stable_short_text_hash(text: Any) -> str:
    normalized = normalize_text(text)
    if not normalized:
        return ""
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()[:16]


def sha256_text(text: Any) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def sha256_json(value: Any) -> str:
    return hashlib.sha256(stable_json_dumps(value).encode("utf-8")).hexdigest()


def response_to_text(response_payload: Any) -> str:
    if isinstance(response_payload, str):
        return response_payload
    if isinstance(response_payload, dict):
        content = response_payload.get("content")
        if isinstance(content, str):
            return content
        if content is not None:
            return normalize_text(content)
    return normalize_text(response_payload)


def response_has_final_answer(response_payload: Any) -> bool:
    return "Final Answer:" in response_to_text(response_payload)


def infer_agent_role(agent_name: Optional[str]) -> str:
    normalized = normalize_text(agent_name).lower()
    if "planner" in normalized:
        return "planner"
    if "navigator" in normalized:
        return "navigator"
    if "editor" in normalized:
        return "editor"
    if "executor" in normalized:
        return "executor"
    if "manager" in normalized or "hyperagent" in normalized:
        return "manager"
    if "admin" in normalized:
        return "admin"
    if "summarizer" in normalized:
        return "summarizer"
    return normalized or "unknown"


def intern_name_to_agent_role(intern_name: str) -> Optional[str]:
    normalized = normalize_text(intern_name).lower()
    if "navigator" in normalized:
        return "navigator"
    if "editor" in normalized:
        return "editor"
    if "executor" in normalized:
        return "executor"
    if "planner" in normalized:
        return "planner"
    return None


def parse_delegation_directive(text: Any) -> Optional[Dict[str, str]]:
    normalized = normalize_text(text)
    if not normalized:
        return None

    intern_match = _INTERN_PATTERN.search(normalized)
    subgoal_match = _SUBGOAL_PATTERN.search(normalized)
    if not intern_match:
        return None

    intern_name = normalize_text(intern_match.group(1))
    agent_role = intern_name_to_agent_role(intern_name)
    if not agent_role:
        return None

    subgoal = normalize_subgoal(subgoal_match.group(1)) if subgoal_match else ""
    return {
        "agent_role": agent_role,
        "intern_name": intern_name,
        "normalized_subgoal": subgoal,
    }


def is_request_final_answer_turn(messages: Iterable[Dict[str, Any]]) -> bool:
    message_list = list(messages)
    if not message_list:
        return False
    last_message = message_list[-1]
    content = normalize_text(last_message.get("content"))
    if not content:
        return False
    if "Final Answer:" in content:
        return True
    if "Observation:" in content and "Action:" not in content:
        return True
    return False


def extract_action_signature(code_blocks) -> Dict[str, str]:
    if len(code_blocks) != 1:
        return {
            "normalized_language": "",
            "tool_name": "",
            "action_signature": "",
            "action_signature_hash": "",
            "normalized_shell_block": "",
        }

    language, code = code_blocks[0]
    normalized_language = normalize_tool_name(language)
    normalized_code = normalize_action_code(code)
    details = {
        "normalized_language": normalized_language,
        "tool_name": "",
        "action_signature": "",
        "action_signature_hash": "",
        "normalized_shell_block": "",
    }

    if normalized_language in PYTHON_ACTION_LANGUAGES:
        for raw_line in normalize_text(code).splitlines():
            normalized_line = normalize_space(raw_line)
            if not normalized_line or normalized_line.startswith("#"):
                continue
            match = _TOOL_CALL_WITH_ARGS_RE.search(normalized_line)
            if match:
                tool_name = normalize_tool_name(match.group(1))
                args = normalize_python_call_args(match.group(2))
                action_signature = f"{tool_name}({args})"
                details.update(
                    {
                        "tool_name": tool_name,
                        "action_signature": action_signature,
                        "action_signature_hash": stable_short_text_hash(action_signature),
                    }
                )
                return details
        if normalized_code:
            details.update(
                {
                    "action_signature": normalized_code,
                    "action_signature_hash": stable_short_text_hash(normalized_code),
                }
            )
        return details

    if normalized_language in SHELL_ACTION_LANGUAGES and normalized_code:
        details.update(
            {
                "tool_name": "bash",
                "action_signature": normalized_code,
                "action_signature_hash": stable_short_text_hash(normalized_code),
                "normalized_shell_block": normalized_code,
            }
        )
        return details

    if normalized_code:
        details.update(
            {
                "action_signature": normalized_code,
                "action_signature_hash": stable_short_text_hash(normalized_code),
            }
        )
    return details


def parse_tool_call_info(code_blocks) -> Dict[str, Any]:
    action_signature = extract_action_signature(code_blocks)
    if len(code_blocks) != 1:
        return {
            "tool_signature": "multi:block",
            "tool_name": None,
            "cacheable": False,
            "read_only_tool_stage": False,
            "normalized_cacheable": False,
            "executor_repeat_cacheable": False,
            "normalized_tool_name": None,
            **action_signature,
        }

    language, code = code_blocks[0]
    normalized_language = action_signature["normalized_language"] or (language or "").lower()

    if normalized_language in PYTHON_ACTION_LANGUAGES:
        tool_name = action_signature["tool_name"] or None
        if not tool_name:
            return {
                "tool_signature": "jupyter:python",
                "tool_name": None,
                "cacheable": False,
                "read_only_tool_stage": False,
                "normalized_cacheable": False,
                "executor_repeat_cacheable": False,
                "normalized_tool_name": None,
                **action_signature,
            }
        read_only = tool_name in READ_ONLY_TOOL_NAMES
        return {
            "tool_signature": f"jupyter:{tool_name}",
            "tool_name": tool_name,
            "cacheable": read_only,
            "read_only_tool_stage": read_only,
            "normalized_cacheable": read_only and bool(action_signature["action_signature_hash"]),
            "executor_repeat_cacheable": False,
            "normalized_tool_name": tool_name,
            **action_signature,
        }

    if normalized_language in SHELL_ACTION_LANGUAGES:
        return {
            "tool_signature": "docker:bash",
            "tool_name": "bash",
            "cacheable": False,
            "read_only_tool_stage": False,
            "normalized_cacheable": False,
            "executor_repeat_cacheable": bool(action_signature["normalized_shell_block"]),
            "normalized_tool_name": "bash",
            **action_signature,
        }

    return {
        "tool_signature": f"unknown:{normalized_language or 'plain'}",
        "tool_name": None,
        "cacheable": False,
        "read_only_tool_stage": False,
        "normalized_cacheable": False,
        "executor_repeat_cacheable": False,
        "normalized_tool_name": action_signature["tool_name"] or None,
        **action_signature,
    }


def _extract_fenced_code_blocks(text: Any):
    normalized = normalize_text(text)
    return [
        ((language or "").strip().lower(), code)
        for language, code in _FENCED_CODE_BLOCK_PATTERN.findall(normalized)
    ]


def _message_looks_like_grounded_observation(message: Dict[str, Any]) -> bool:
    role = normalize_text(message.get("role")).lower()
    content = normalize_text(message.get("content"))
    if role == "tool":
        return True
    if "Observation:" in content:
        return True
    if "exitcode:" in content and "Code output:" in content:
        return True
    return False


def derive_stage_reuse_signature(messages: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    raw_tail_size = os.environ.get("HYPERAGENT_STAGE_REUSE_TAIL_MESSAGES", "3")
    try:
        tail_size = max(2, int(raw_tail_size))
    except ValueError:
        tail_size = 3

    normalized_messages = [
        {
            "role": normalize_text(message.get("role")).lower(),
            "content": normalize_text(message.get("content")),
        }
        for message in messages
        if isinstance(message, dict)
    ]
    candidate_messages = [
        message for message in normalized_messages if message.get("role") != "system"
    ] or normalized_messages
    if not candidate_messages:
        return {
            "eligible": False,
            "stage_kind": "",
            "tail_messages_hash": "",
            "tail_message_count": 0,
            "anchor_message_hash": "",
            "anchor_message_role": "",
            "tool_signature": "",
        }

    tail_messages = candidate_messages[-tail_size:]
    anchor_indices = [
        index
        for index, message in enumerate(tail_messages)
        if _message_looks_like_grounded_observation(message)
    ]
    if not anchor_indices:
        return {
            "eligible": False,
            "stage_kind": "",
            "tail_messages_hash": sha256_json(tail_messages),
            "tail_message_count": len(tail_messages),
            "anchor_message_hash": "",
            "anchor_message_role": "",
            "tool_signature": "",
        }

    anchor_index = anchor_indices[-1]
    anchor_message = tail_messages[anchor_index]
    action_message = tail_messages[anchor_index - 1] if anchor_index > 0 else None
    tool_signature = ""
    if action_message is not None:
        tool_signature = parse_tool_call_info(
            _extract_fenced_code_blocks(action_message.get("content"))
        )["tool_signature"]

    return {
        "eligible": True,
        "stage_kind": "grounded_followup",
        "tail_messages_hash": sha256_json(tail_messages),
        "tail_message_count": len(tail_messages),
        "anchor_message_hash": sha256_text(anchor_message.get("content")),
        "anchor_message_role": anchor_message.get("role"),
        "tool_signature": tool_signature,
    }


def _find_last_action_info(messages: list[Dict[str, Any]], search_end_index: int) -> Dict[str, Any]:
    if search_end_index < 0:
        return {
            "tool_signature": "",
            "tool_name": "",
            "action_signature_hash": "",
        }

    for index in range(min(search_end_index, len(messages) - 1), -1, -1):
        message = messages[index]
        tool_info = parse_tool_call_info(_extract_fenced_code_blocks(message.get("content")))
        if tool_info.get("action_signature_hash"):
            return {
                "tool_signature": tool_info.get("tool_signature", ""),
                "tool_name": tool_info.get("tool_name") or "",
                "action_signature_hash": tool_info.get("action_signature_hash", ""),
            }

    return {
        "tool_signature": "",
        "tool_name": "",
        "action_signature_hash": "",
    }


def derive_normalized_stage_reuse_signature(messages: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    normalized_messages = [
        {
            "role": normalize_text(message.get("role")).lower(),
            "content": normalize_text(message.get("content")),
        }
        for message in messages
        if isinstance(message, dict)
    ]
    candidate_messages = [
        message for message in normalized_messages if message.get("role") != "system"
    ] or normalized_messages
    if not candidate_messages:
        return {
            "eligible": False,
            "stage_kind": "",
            "anchor_message_hash": "",
            "anchor_message_role": "",
            "pre_anchor_message_hash": "",
            "pre_anchor_message_role": "",
            "tool_signature": "",
            "tool_name": "",
            "action_signature_hash": "",
        }

    anchor_indices = [
        index
        for index, message in enumerate(candidate_messages)
        if _message_looks_like_grounded_observation(message)
    ]
    if anchor_indices:
        anchor_index = anchor_indices[-1]
        stage_kind = "grounded_followup"
        search_end_index = anchor_index - 1
    else:
        anchor_index = len(candidate_messages) - 1
        stage_kind = "llm_followup"
        search_end_index = anchor_index

    anchor_message = candidate_messages[anchor_index]
    pre_anchor_message = candidate_messages[anchor_index - 1] if anchor_index > 0 else None
    action_info = _find_last_action_info(candidate_messages, search_end_index)
    if stage_kind == "grounded_followup" and not (
        action_info["action_signature_hash"] or action_info["tool_signature"] or action_info["tool_name"]
    ):
        return {
            "eligible": False,
            "stage_kind": stage_kind,
            "anchor_message_hash": sha256_text(anchor_message.get("content")),
            "anchor_message_role": anchor_message.get("role"),
            "pre_anchor_message_hash": (
                sha256_text(pre_anchor_message.get("content")) if pre_anchor_message else ""
            ),
            "pre_anchor_message_role": pre_anchor_message.get("role") if pre_anchor_message else "",
            "tool_signature": "",
            "tool_name": "",
            "action_signature_hash": "",
        }
    return {
        "eligible": True,
        "stage_kind": stage_kind,
        "anchor_message_hash": sha256_text(anchor_message.get("content")),
        "anchor_message_role": anchor_message.get("role"),
        "pre_anchor_message_hash": (
            sha256_text(pre_anchor_message.get("content")) if pre_anchor_message else ""
        ),
        "pre_anchor_message_role": pre_anchor_message.get("role") if pre_anchor_message else "",
        "tool_signature": action_info["tool_signature"],
        "tool_name": normalize_tool_name(action_info["tool_name"]),
        "action_signature_hash": action_info["action_signature_hash"],
    }


def derive_post_tool_reply_signature(messages: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    normalized_messages = [
        {
            "role": normalize_text(message.get("role")).lower(),
            "content": normalize_text(message.get("content")),
        }
        for message in messages
        if isinstance(message, dict)
    ]
    candidate_messages = [
        message for message in normalized_messages if message.get("role") != "system"
    ] or normalized_messages
    if not candidate_messages:
        return {
            "eligible": False,
            "anchor_message_hash": "",
            "anchor_message_role": "",
            "pre_anchor_message_hash": "",
            "pre_anchor_message_role": "",
            "tool_signature": "",
            "tool_name": "",
            "action_signature_hash": "",
        }

    anchor_indices = [
        index
        for index, message in enumerate(candidate_messages)
        if _message_looks_like_grounded_observation(message)
    ]
    if not anchor_indices:
        return {
            "eligible": False,
            "anchor_message_hash": "",
            "anchor_message_role": "",
            "pre_anchor_message_hash": "",
            "pre_anchor_message_role": "",
            "tool_signature": "",
            "tool_name": "",
            "action_signature_hash": "",
        }

    anchor_index = anchor_indices[-1]
    anchor_message = candidate_messages[anchor_index]
    pre_anchor_message = candidate_messages[anchor_index - 1] if anchor_index > 0 else None
    action_info = _find_last_action_info(candidate_messages, anchor_index - 1)
    if not (
        action_info["action_signature_hash"] or action_info["tool_signature"] or action_info["tool_name"]
    ):
        return {
            "eligible": False,
            "anchor_message_hash": sha256_text(anchor_message.get("content")),
            "anchor_message_role": anchor_message.get("role"),
            "pre_anchor_message_hash": (
                sha256_text(pre_anchor_message.get("content")) if pre_anchor_message else ""
            ),
            "pre_anchor_message_role": pre_anchor_message.get("role") if pre_anchor_message else "",
            "tool_signature": "",
            "tool_name": "",
            "action_signature_hash": "",
        }

    return {
        "eligible": True,
        "anchor_message_hash": sha256_text(anchor_message.get("content")),
        "anchor_message_role": anchor_message.get("role"),
        "pre_anchor_message_hash": (
            sha256_text(pre_anchor_message.get("content")) if pre_anchor_message else ""
        ),
        "pre_anchor_message_role": pre_anchor_message.get("role") if pre_anchor_message else "",
        "tool_signature": action_info["tool_signature"],
        "tool_name": normalize_tool_name(action_info["tool_name"]),
        "action_signature_hash": action_info["action_signature_hash"],
    }


def _derive_vllm_metrics_url(base_url: Optional[str]) -> Optional[str]:
    explicit = os.environ.get("HYPERAGENT_VLLM_METRICS_URL")
    if explicit:
        return explicit
    if not base_url:
        return None

    parsed = urlparse(base_url)
    path = parsed.path.rstrip("/")
    if path.endswith("/v1"):
        path = f"{path[:-3]}/metrics"
    elif not path:
        path = "/metrics"
    else:
        path = f"{path}/metrics"
    return urlunparse(parsed._replace(path=path, params="", query="", fragment=""))


def parse_prometheus_metric_sums(text: str, metric_names: Iterable[str]) -> Dict[str, Optional[float]]:
    requested = set(metric_names)
    totals: Dict[str, Optional[float]] = {name: None for name in requested}
    sums = {name: 0.0 for name in requested}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROMETHEUS_SAMPLE_PATTERN.match(line)
        if not match:
            continue
        name = match.group("name")
        if name not in requested:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        sums[name] += value
        totals[name] = sums[name]

    return totals


def parse_prometheus_metric_names(text: str, *, limit: int = 200) -> list[str]:
    metric_names: list[str] = []
    seen = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROMETHEUS_SAMPLE_PATTERN.match(line)
        if not match:
            continue
        metric_name = match.group("name")
        if metric_name in seen:
            continue
        seen.add(metric_name)
        metric_names.append(metric_name)
        if len(metric_names) >= limit:
            break
    return metric_names


def parse_prometheus_metric_alias_sums(
    text: str,
    metric_aliases: Dict[str, Iterable[str]],
) -> tuple[Dict[str, Optional[float]], Dict[str, list[str]]]:
    alias_to_canonical = {}
    for canonical_name, aliases in metric_aliases.items():
        alias_to_canonical[canonical_name] = canonical_name
        for alias in aliases:
            alias_to_canonical[alias] = canonical_name

    totals: Dict[str, Optional[float]] = {name: None for name in metric_aliases}
    sums = {name: 0.0 for name in metric_aliases}
    matched_metric_names = {name: [] for name in metric_aliases}

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROMETHEUS_SAMPLE_PATTERN.match(line)
        if not match:
            continue
        metric_name = match.group("name")
        canonical_name = alias_to_canonical.get(metric_name)
        if canonical_name is None:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        sums[canonical_name] += value
        totals[canonical_name] = sums[canonical_name]
        if metric_name not in matched_metric_names[canonical_name]:
            matched_metric_names[canonical_name].append(metric_name)

    return totals, matched_metric_names


def _compute_counter_delta(start_snapshot: Optional[Dict[str, Optional[float]]], end_snapshot: Optional[Dict[str, Optional[float]]]):
    if not start_snapshot or not end_snapshot:
        return None
    delta = {}
    for key, start_value in start_snapshot.items():
        end_value = end_snapshot.get(key)
        if start_value is None or end_value is None:
            delta[key] = None
        else:
            delta[key] = end_value - start_value
    return delta


def zero_vllm_counter_values() -> Dict[str, float]:
    return {metric_name: 0.0 for metric_name in _VLLM_METRIC_ALIASES}


def extract_llm_cache_settings(llm_config: Any, explicit_cache: Any = None) -> Dict[str, Any]:
    metadata = {
        "external_cache_arg_present": explicit_cache is not None,
        "external_cache_type": type(explicit_cache).__name__ if explicit_cache is not None else None,
        "configured_cache_seed": None,
        "configured_cache_seed_explicit": False,
    }
    candidate_configs = []
    if isinstance(llm_config, dict):
        candidate_configs.append(llm_config)
        config_list = llm_config.get("config_list")
        if isinstance(config_list, list):
            candidate_configs.extend(item for item in config_list if isinstance(item, dict))
    elif isinstance(llm_config, list):
        candidate_configs.extend(item for item in llm_config if isinstance(item, dict))

    for candidate in candidate_configs:
        if "cache_seed" not in candidate:
            continue
        metadata["configured_cache_seed"] = candidate.get("cache_seed")
        metadata["configured_cache_seed_explicit"] = True
        break

    return metadata


@contextlib.contextmanager
def active_agent_scope(agent_name: Optional[str]):
    token = _ACTIVE_AGENT_SCOPE.set(agent_name)
    marker = _push_fallback(_ACTIVE_AGENT_SCOPE_FALLBACK_STACK, agent_name)
    try:
        yield
    finally:
        _ACTIVE_AGENT_SCOPE.reset(token)
        _pop_fallback(_ACTIVE_AGENT_SCOPE_FALLBACK_STACK, marker)


def get_active_agent_scope() -> Optional[str]:
    scoped = _ACTIVE_AGENT_SCOPE.get()
    if scoped is not None:
        return scoped
    return _peek_fallback(_ACTIVE_AGENT_SCOPE_FALLBACK_STACK)


def get_current_run_session():
    session = _RUN_SESSION.get()
    if session is not None:
        return session
    return _peek_fallback(_RUN_SESSION_FALLBACK_STACK)


def set_current_run_session(session):
    token = _RUN_SESSION.set(session)
    marker = _push_fallback(_RUN_SESSION_FALLBACK_STACK, session)
    return _FallbackContextToken(context_token=token, marker=marker)


def reset_current_run_session(token):
    if isinstance(token, _FallbackContextToken):
        _RUN_SESSION.reset(token.context_token)
        _pop_fallback(_RUN_SESSION_FALLBACK_STACK, token.marker)
        return
    _RUN_SESSION.reset(token)


class GpuActivitySampler:
    def __init__(self, sample_interval_s: float):
        self.sample_interval_s = max(0.05, sample_interval_s)
        self.active_gpu_seconds = 0.0
        self.collection_status = "pending"
        self.error = None
        self.gpu_count = 0
        self.samples_collected = 0
        self._stop_event = threading.Event()
        self._thread = None
        self._pynvml = None

    def start(self):
        try:
            import pynvml  # type: ignore
        except Exception as exc:
            self.collection_status = "unavailable"
            self.error = str(exc)
            return

        try:
            pynvml.nvmlInit()
            self._pynvml = pynvml
            self.gpu_count = pynvml.nvmlDeviceGetCount()
        except Exception as exc:
            self.collection_status = "unavailable"
            self.error = str(exc)
            return

        self.collection_status = "collecting"
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        last_ts = time.perf_counter()
        try:
            while not self._stop_event.wait(self.sample_interval_s):
                now = time.perf_counter()
                elapsed = max(0.0, now - last_ts)
                last_ts = now
                for index in range(self.gpu_count):
                    handle = self._pynvml.nvmlDeviceGetHandleByIndex(index)
                    util = self._pynvml.nvmlDeviceGetUtilizationRates(handle)
                    self.active_gpu_seconds += (float(util.gpu) / 100.0) * elapsed
                self.samples_collected += 1
        except Exception as exc:
            self.collection_status = "unavailable"
            self.error = str(exc)
        else:
            if self.collection_status != "unavailable":
                self.collection_status = "collected"

    def stop(self) -> Dict[str, Any]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.sample_interval_s * 2))
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass
        return {
            "collection_status": self.collection_status,
            "active_gpu_seconds": self.active_gpu_seconds if self.collection_status != "unavailable" else None,
            "gpu_count": self.gpu_count or None,
            "sample_interval_s": self.sample_interval_s,
            "samples_collected": self.samples_collected,
            "error": self.error,
        }


class RunMetricsSession:
    def __init__(
        self,
        run_id: str,
        backend: Optional[str],
        model: Optional[str],
        instance_id: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.run_id = run_id
        self.backend = backend
        self.model = model
        self.instance_id = instance_id
        self.base_url = base_url
        self.metrics_url = _derive_vllm_metrics_url(base_url)
        self.cache_enabled = _env_flag("HYPERAGENT_STAGE_CACHE_ENABLED", default=False)
        self.executor_repeat_cache_enabled = _env_flag(
            "HYPERAGENT_EXECUTOR_REPEAT_CACHE_ENABLED",
            default=False,
        )
        self.normalized_cache_key_version = NORMALIZED_CACHE_KEY_VERSION
        self.per_request_vllm_counters_enabled = _env_flag(
            "HYPERAGENT_RECORD_PER_REQUEST_VLLM_COUNTERS",
            default=True,
        )
        self.llm_requests = []
        self.tool_stages = []
        self.delegation_contexts: Dict[str, Dict[str, str]] = {}
        self.num_turns_context_trimmed = 0
        self.num_context_retry_events = 0
        self.total_dropped_context_messages = 0
        self.num_vllm_requests_executed = 0
        self.num_vllm_requests_avoided = 0
        self.num_cache_hits = 0
        self.num_llm_cache_hits = 0
        self.num_stage_reuse_hits = 0
        self.num_tool_cache_hits = 0
        self.num_normalized_stage_reuse_hits = 0
        self.num_relaxed_stage_reuse_hits = 0
        self.num_normalized_tool_cache_hits = 0
        self.num_post_tool_reply_hits = 0
        self.num_executor_repeat_hits = 0
        self.num_llm_requests_served_by_vllm = 0
        self.num_llm_requests_not_served_by_vllm = 0
        self.num_llm_requests_unknown_vllm_provenance = 0
        self._llm_cache = {}
        self._stage_reuse_cache = {}
        self._normalized_stage_reuse_cache = {}
        self._relaxed_stage_reuse_cache = {}
        self._post_tool_reply_cache = {}
        self._tool_cache = {}
        self._normalized_tool_cache = {}
        self._executor_repeat_cache = {}
        self._request_index = 0
        self._tool_stage_index = 0
        self.start_ts = None
        self.end_ts = None
        self.wall_solve_time_s = None
        self._start_perf_counter = None
        self._gpu_sampler = GpuActivitySampler(_env_float("HYPERAGENT_GPU_SAMPLE_INTERVAL_S", 0.2))
        self.gpu_snapshot = {
            "collection_status": "pending",
            "active_gpu_seconds": None,
            "gpu_count": None,
            "sample_interval_s": self._gpu_sampler.sample_interval_s,
            "samples_collected": 0,
            "error": None,
        }
        self.vllm_snapshot = {
            "collection_status": "pending",
            "url": self.metrics_url,
            "start": None,
            "end": None,
            "delta": None,
            "matched_metric_names": {
                "start": None,
                "end": None,
            },
            "observed_metric_names": {
                "start": None,
                "end": None,
            },
            "error": None,
        }

    def _is_vllm_backend(self) -> bool:
        backend = (self.backend or "").lower()
        return "vllm" in backend

    def start(self):
        self.start_ts = _utc_now_iso()
        self._start_perf_counter = time.perf_counter()
        self.gpu_snapshot["collection_status"] = "pending"
        self._gpu_sampler.start()
        self.gpu_snapshot["collection_status"] = self._gpu_sampler.collection_status
        start_snapshot, matched_metric_names, observed_metric_names = self._fetch_vllm_snapshot()
        self.vllm_snapshot["start"] = start_snapshot
        self.vllm_snapshot["matched_metric_names"]["start"] = matched_metric_names
        self.vllm_snapshot["observed_metric_names"]["start"] = observed_metric_names

    def finish(self):
        self.end_ts = _utc_now_iso()
        if self._start_perf_counter is not None:
            self.wall_solve_time_s = max(0.0, time.perf_counter() - self._start_perf_counter)
        self.gpu_snapshot = self._gpu_sampler.stop()
        end_snapshot, matched_metric_names, observed_metric_names = self._fetch_vllm_snapshot()
        self.vllm_snapshot["end"] = end_snapshot
        self.vllm_snapshot["matched_metric_names"]["end"] = matched_metric_names
        self.vllm_snapshot["observed_metric_names"]["end"] = observed_metric_names
        self.vllm_snapshot["delta"] = _compute_counter_delta(self.vllm_snapshot["start"], end_snapshot)

    def _fetch_vllm_snapshot(
        self,
    ) -> tuple[
        Optional[Dict[str, Optional[float]]],
        Optional[Dict[str, list[str]]],
        Optional[list[str]],
    ]:
        if not self._is_vllm_backend() or not self.metrics_url:
            self.vllm_snapshot["collection_status"] = "unavailable"
            return None, None, None
        try:
            response = requests.get(self.metrics_url, timeout=2.0)
            response.raise_for_status()
            observed_metric_names = parse_prometheus_metric_names(response.text)
            snapshot, matched_metric_names = parse_prometheus_metric_alias_sums(
                response.text,
                _VLLM_METRIC_ALIASES,
            )
        except Exception as exc:
            self.vllm_snapshot["collection_status"] = "unavailable"
            self.vllm_snapshot["error"] = str(exc)
            return None, None, None

        matched_any_vllm_metric = any(matched_metric_names.values())
        self.vllm_snapshot["collection_status"] = (
            "collected" if matched_any_vllm_metric else "collected_no_matching_vllm_metrics"
        )
        return snapshot, matched_metric_names, observed_metric_names

    def capture_vllm_request_snapshot(self) -> Optional[Dict[str, Optional[float]]]:
        if not self._is_vllm_backend() or not self.per_request_vllm_counters_enabled:
            return None
        snapshot, _, _ = self._fetch_vllm_snapshot()
        return snapshot

    def compute_vllm_request_delta(
        self,
        start_snapshot: Optional[Dict[str, Optional[float]]],
        end_snapshot: Optional[Dict[str, Optional[float]]],
    ) -> Optional[Dict[str, Optional[float]]]:
        if not self._is_vllm_backend():
            return None
        return _compute_counter_delta(start_snapshot, end_snapshot)

    def record_context_trim(self, trimmed: bool, dropped_messages: int):
        if trimmed:
            self.num_turns_context_trimmed += 1
        self.total_dropped_context_messages += max(0, dropped_messages)

    def record_context_retry(self):
        self.num_context_retry_events += 1

    def update_delegation_from_text(self, text: Any):
        directive = parse_delegation_directive(text)
        if not directive:
            return
        self.delegation_contexts[directive["agent_role"]] = directive

    def resolve_agent_context(self, agent_name: Optional[str] = None) -> Dict[str, str]:
        scoped_name = agent_name or get_active_agent_scope()
        agent_role = infer_agent_role(scoped_name)
        delegated = deepcopy(self.delegation_contexts.get(agent_role, {}))
        intern_name = delegated.get("intern_name") or (agent_role.title() if agent_role else "Unknown")
        normalized_subgoal = delegated.get("normalized_subgoal", "")
        return {
            "agent_role": agent_role,
            "intern_name": intern_name,
            "intern_name_or_agent_role": intern_name or agent_role,
            "normalized_subgoal": normalize_subgoal(normalized_subgoal),
        }

    def next_request_index(self) -> int:
        self._request_index += 1
        return self._request_index

    def next_tool_stage_index(self) -> int:
        self._tool_stage_index += 1
        return self._tool_stage_index

    def llm_cache_key(self, *, agent_context: Dict[str, str], sanitized_messages_hash: str, is_final_answer_turn: bool):
        return stable_json_dumps(
            {
                "backend": self.backend,
                "model": self.model,
                "agent_role": agent_context["agent_role"],
                "intern_name_or_agent_role": agent_context["intern_name_or_agent_role"],
                "normalized_subgoal": normalize_subgoal(agent_context["normalized_subgoal"]),
                "is_final_answer_turn": bool(is_final_answer_turn),
                "sanitized_messages_hash": sanitized_messages_hash,
            }
        )

    def lookup_llm_cache(self, key: Optional[str]):
        if not self.cache_enabled or not key:
            return None
        return deepcopy(self._llm_cache.get(key))

    def store_llm_cache(self, key: Optional[str], value: Dict[str, Any]):
        if not self.cache_enabled or not key:
            return
        self._llm_cache[key] = deepcopy(value)

    def stage_reuse_key(
        self,
        *,
        agent_context: Dict[str, str],
        stage_signature: Dict[str, Any],
        is_final_answer_turn: bool,
    ):
        if not self.cache_enabled or not stage_signature.get("eligible"):
            return None
        return stable_json_dumps(
            {
                "agent_role": agent_context["agent_role"],
                "intern_name_or_agent_role": agent_context["intern_name_or_agent_role"],
                "normalized_subgoal": normalize_subgoal(agent_context["normalized_subgoal"]),
                "stage_kind": stage_signature.get("stage_kind", ""),
                "tool_signature": stage_signature.get("tool_signature", ""),
                "tail_message_count": stage_signature.get("tail_message_count", 0),
                "tail_messages_hash": stage_signature.get("tail_messages_hash", ""),
                "anchor_message_role": stage_signature.get("anchor_message_role", ""),
                "anchor_message_hash": stage_signature.get("anchor_message_hash", ""),
                "is_final_answer_turn": bool(is_final_answer_turn),
            }
        )

    def lookup_stage_reuse(self, key: Optional[str]):
        if not self.cache_enabled or not key:
            return None
        return deepcopy(self._stage_reuse_cache.get(key))

    def store_stage_reuse(self, key: Optional[str], value: Dict[str, Any]):
        if not self.cache_enabled or not key:
            return
        self._stage_reuse_cache[key] = deepcopy(value)

    def normalized_stage_reuse_key(
        self,
        *,
        agent_context: Dict[str, str],
        stage_signature: Dict[str, Any],
        is_final_answer_turn: bool,
    ):
        if not self.cache_enabled or not stage_signature.get("eligible"):
            return None
        return stable_json_dumps(
            {
                "cache_key_version": self.normalized_cache_key_version,
                "agent_role": agent_context["agent_role"],
                "intern_name_or_agent_role": agent_context["intern_name_or_agent_role"],
                "normalized_subgoal": normalize_subgoal(agent_context["normalized_subgoal"]),
                "stage_kind": stage_signature.get("stage_kind", ""),
                "tool_signature": stage_signature.get("tool_signature", ""),
                "tool_name": normalize_tool_name(stage_signature.get("tool_name")),
                "action_signature_hash": stage_signature.get("action_signature_hash", ""),
                "anchor_message_role": stage_signature.get("anchor_message_role", ""),
                "anchor_message_hash": stage_signature.get("anchor_message_hash", ""),
                "pre_anchor_message_role": stage_signature.get("pre_anchor_message_role", ""),
                "pre_anchor_message_hash": stage_signature.get("pre_anchor_message_hash", ""),
                "is_final_answer_turn": bool(is_final_answer_turn),
            }
        )

    def lookup_normalized_stage_reuse(self, key: Optional[str]):
        if not self.cache_enabled or not key:
            return None
        return deepcopy(self._normalized_stage_reuse_cache.get(key))

    def store_normalized_stage_reuse(self, key: Optional[str], value: Dict[str, Any]):
        if not self.cache_enabled or not key:
            return
        self._normalized_stage_reuse_cache[key] = deepcopy(value)

    def relaxed_stage_reuse_key(
        self,
        *,
        agent_context: Dict[str, str],
        stage_signature: Dict[str, Any],
        is_final_answer_turn: bool,
    ):
        if not self.cache_enabled or not stage_signature.get("eligible"):
            return None
        if stage_signature.get("stage_kind") != "grounded_followup":
            return None
        if not stage_signature.get("anchor_message_hash"):
            return None
        if not (
            stage_signature.get("action_signature_hash")
            or stage_signature.get("tool_signature")
            or stage_signature.get("tool_name")
        ):
            return None
        return stable_json_dumps(
            {
                "cache_key_version": self.normalized_cache_key_version,
                "agent_role": agent_context["agent_role"],
                "normalized_subgoal": normalize_subgoal(agent_context["normalized_subgoal"]),
                "stage_kind": stage_signature.get("stage_kind", ""),
                "tool_signature": stage_signature.get("tool_signature", ""),
                "tool_name": normalize_tool_name(stage_signature.get("tool_name")),
                "action_signature_hash": stage_signature.get("action_signature_hash", ""),
                "anchor_message_role": stage_signature.get("anchor_message_role", ""),
                "anchor_message_hash": stage_signature.get("anchor_message_hash", ""),
                "is_final_answer_turn": bool(is_final_answer_turn),
            }
        )

    def lookup_relaxed_stage_reuse(self, key: Optional[str]):
        if not self.cache_enabled or not key:
            return None
        return deepcopy(self._relaxed_stage_reuse_cache.get(key))

    def store_relaxed_stage_reuse(self, key: Optional[str], value: Dict[str, Any]):
        if not self.cache_enabled or not key:
            return
        self._relaxed_stage_reuse_cache[key] = deepcopy(value)

    def lookup_any_stage_reuse(
        self,
        *,
        strict_key: Optional[str],
        normalized_key: Optional[str],
        relaxed_key: Optional[str] = None,
    ) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
        cached_stage_response = self.lookup_stage_reuse(strict_key)
        if cached_stage_response is not None:
            return "strict_stage_reuse", cached_stage_response
        cached_stage_response = self.lookup_normalized_stage_reuse(normalized_key)
        if cached_stage_response is not None:
            return "normalized_stage_reuse", cached_stage_response
        cached_stage_response = self.lookup_relaxed_stage_reuse(relaxed_key)
        if cached_stage_response is not None:
            return "relaxed_stage_reuse", cached_stage_response
        return None, None

    def post_tool_reply_key(
        self,
        *,
        agent_context: Dict[str, str],
        stage_signature: Dict[str, Any],
        is_final_answer_turn: bool,
    ):
        if not self.cache_enabled or not stage_signature.get("eligible"):
            return None
        return stable_json_dumps(
            {
                "cache_key_version": self.normalized_cache_key_version,
                "agent_role": agent_context["agent_role"],
                "intern_name_or_agent_role": agent_context["intern_name_or_agent_role"],
                "normalized_subgoal": normalize_subgoal(agent_context["normalized_subgoal"]),
                "tool_signature": stage_signature.get("tool_signature", ""),
                "tool_name": normalize_tool_name(stage_signature.get("tool_name")),
                "action_signature_hash": stage_signature.get("action_signature_hash", ""),
                "anchor_message_role": stage_signature.get("anchor_message_role", ""),
                "anchor_message_hash": stage_signature.get("anchor_message_hash", ""),
                "pre_anchor_message_role": stage_signature.get("pre_anchor_message_role", ""),
                "pre_anchor_message_hash": stage_signature.get("pre_anchor_message_hash", ""),
                "is_final_answer_turn": bool(is_final_answer_turn),
            }
        )

    def lookup_post_tool_reply(self, key: Optional[str]):
        if not self.cache_enabled or not key:
            return None
        return deepcopy(self._post_tool_reply_cache.get(key))

    def store_post_tool_reply(self, key: Optional[str], value: Dict[str, Any]):
        if not self.cache_enabled or not key:
            return
        self._post_tool_reply_cache[key] = deepcopy(value)

    def store_stage_reuse_variants(
        self,
        *,
        strict_key: Optional[str],
        normalized_key: Optional[str],
        relaxed_key: Optional[str] = None,
        value: Dict[str, Any],
    ):
        self.store_stage_reuse(strict_key, value)
        self.store_normalized_stage_reuse(normalized_key, value)
        self.store_relaxed_stage_reuse(relaxed_key, value)

    def tool_cache_key(
        self,
        *,
        agent_context: Dict[str, str],
        tool_signature: str,
        normalized_interpreter_input_hash: str,
        code_block_hash: str,
    ):
        return stable_json_dumps(
            {
                "agent_role": agent_context["agent_role"],
                "intern_name_or_agent_role": agent_context["intern_name_or_agent_role"],
                "normalized_subgoal": normalize_subgoal(agent_context["normalized_subgoal"]),
                "tool_signature": tool_signature,
                "normalized_interpreter_input_hash": normalized_interpreter_input_hash,
                "code_block_hash": code_block_hash,
            }
        )

    def lookup_tool_cache(self, key: Optional[str]):
        if not self.cache_enabled or not key:
            return None
        return deepcopy(self._tool_cache.get(key))

    def store_tool_cache(self, key: Optional[str], value: Dict[str, Any]):
        if not self.cache_enabled or not key:
            return
        self._tool_cache[key] = deepcopy(value)

    def normalized_tool_cache_key(
        self,
        *,
        agent_context: Dict[str, str],
        tool_name: str,
        action_signature_hash: str,
    ):
        if not self.cache_enabled or not tool_name or not action_signature_hash:
            return None
        return stable_json_dumps(
            {
                "cache_key_version": self.normalized_cache_key_version,
                "agent_role": agent_context["agent_role"],
                "intern_name_or_agent_role": agent_context["intern_name_or_agent_role"],
                "normalized_subgoal": normalize_subgoal(agent_context["normalized_subgoal"]),
                "tool_name": normalize_tool_name(tool_name),
                "action_signature_hash": action_signature_hash,
            }
        )

    def lookup_normalized_tool_cache(self, key: Optional[str]):
        if not self.cache_enabled or not key:
            return None
        return deepcopy(self._normalized_tool_cache.get(key))

    def store_normalized_tool_cache(self, key: Optional[str], value: Dict[str, Any]):
        if not self.cache_enabled or not key:
            return
        self._normalized_tool_cache[key] = deepcopy(value)

    def executor_repeat_cache_key(
        self,
        *,
        agent_context: Dict[str, str],
        normalized_shell_block: str,
    ):
        if not self.cache_enabled or not normalized_shell_block:
            return None
        return stable_json_dumps(
            {
                "cache_key_version": self.normalized_cache_key_version,
                "agent_role": agent_context["agent_role"],
                "intern_name_or_agent_role": agent_context["intern_name_or_agent_role"],
                "normalized_subgoal": normalize_subgoal(agent_context["normalized_subgoal"]),
                "normalized_shell_block_hash": stable_short_text_hash(normalized_shell_block),
            }
        )

    def lookup_executor_repeat_cache(self, key: Optional[str]):
        if not self.cache_enabled or not key:
            return None
        return deepcopy(self._executor_repeat_cache.get(key))

    def store_executor_repeat_cache(self, key: Optional[str], value: Dict[str, Any]):
        if not self.cache_enabled or not key:
            return
        self._executor_repeat_cache[key] = deepcopy(value)

    def _infer_served_by_vllm(
        self,
        *,
        cache_kind: Optional[str],
        executed_on_vllm: bool,
        backend_counters_delta: Optional[Dict[str, Optional[float]]],
    ) -> Optional[bool]:
        if not executed_on_vllm:
            return False
        if cache_kind in {
            "exact_request",
            "stage_reuse",
            "strict_stage_reuse",
            "normalized_stage_reuse",
            "relaxed_stage_reuse",
            "post_tool_reply",
        }:
            return False
        if backend_counters_delta is None:
            return None

        observed_signal = False
        for metric_name in _VLLM_BACKEND_SIGNAL_METRICS:
            metric_delta = backend_counters_delta.get(metric_name)
            if metric_delta is None:
                continue
            observed_signal = True
            if metric_delta > 0:
                return True
        if observed_signal:
            return False
        return None

    def _infer_backend_provenance(
        self,
        *,
        cache_kind: Optional[str],
        executed_on_vllm: bool,
        served_by_vllm: Optional[bool],
    ) -> str:
        if cache_kind == "exact_request":
            return "exact_request_cache"
        if cache_kind in {
            "stage_reuse",
            "strict_stage_reuse",
            "normalized_stage_reuse",
            "relaxed_stage_reuse",
        }:
            return "stage_reuse_cache"
        if cache_kind == "post_tool_reply":
            return "post_tool_reply_cache"
        if not executed_on_vllm:
            return "non_vllm_backend"
        if served_by_vllm is True:
            return "vllm"
        if served_by_vllm is False:
            return "not_observed_on_vllm_backend"
        return "unknown_vllm_provenance"

    def annotate_llm_request(self, record: Dict[str, Any]) -> Dict[str, Any]:
        annotated = deepcopy(record)
        cache_kind = normalize_text(annotated.get("cache_kind")).lower() or None
        executed_on_vllm = bool(annotated.get("executed_on_vllm"))
        backend_counters_delta = annotated.get("backend_counters_delta")
        if backend_counters_delta is None and executed_on_vllm and cache_kind in {
            "exact_request",
            "stage_reuse",
            "strict_stage_reuse",
            "normalized_stage_reuse",
            "relaxed_stage_reuse",
            "post_tool_reply",
        }:
            backend_counters_delta = zero_vllm_counter_values()
            annotated["backend_counters_delta"] = deepcopy(backend_counters_delta)

        annotated["llm_response_cache_hit"] = cache_kind == "exact_request"
        annotated["strict_stage_reuse_hit"] = cache_kind in {"stage_reuse", "strict_stage_reuse"}
        annotated["normalized_stage_reuse_hit"] = cache_kind == "normalized_stage_reuse"
        annotated["relaxed_stage_reuse_hit"] = cache_kind == "relaxed_stage_reuse"
        annotated["post_tool_reply_hit"] = cache_kind == "post_tool_reply"
        annotated["stage_reuse_cache_hit"] = (
            annotated["strict_stage_reuse_hit"]
            or annotated["normalized_stage_reuse_hit"]
            or annotated["relaxed_stage_reuse_hit"]
        )
        annotated["configured_backend_is_vllm"] = executed_on_vllm
        served_by_vllm = self._infer_served_by_vllm(
            cache_kind=cache_kind,
            executed_on_vllm=executed_on_vllm,
            backend_counters_delta=backend_counters_delta,
        )
        annotated["served_by_vllm"] = served_by_vllm
        annotated["backend_provenance"] = self._infer_backend_provenance(
            cache_kind=cache_kind,
            executed_on_vllm=executed_on_vllm,
            served_by_vllm=served_by_vllm,
        )
        annotated.setdefault("external_cache_arg_present", False)
        annotated.setdefault("external_cache_type", None)
        annotated.setdefault("configured_cache_seed", None)
        annotated.setdefault("configured_cache_seed_explicit", False)
        annotated.setdefault("normalized_cache_key_version", self.normalized_cache_key_version)
        return annotated

    def annotate_tool_stage(self, record: Dict[str, Any]) -> Dict[str, Any]:
        annotated = deepcopy(record)
        cache_kind = normalize_text(annotated.get("cache_kind")).lower() or None
        tool_cache_hit = bool(annotated.get("cache_hit"))
        annotated["tool_cache_hit"] = tool_cache_hit
        annotated["normalized_tool_cache_hit"] = cache_kind == "normalized_tool_reuse"
        annotated["executor_repeat_cache_hit"] = cache_kind == "executor_exact_repeat"
        annotated["tool_stage_provenance"] = cache_kind or ("tool_cache" if tool_cache_hit else "executed")
        annotated.setdefault("normalized_cache_key_version", self.normalized_cache_key_version)
        return annotated

    def record_llm_request(self, record: Dict[str, Any]):
        annotated = self.annotate_llm_request(record)
        self.llm_requests.append(annotated)
        if annotated.get("cache_hit"):
            self.num_cache_hits += 1
            cache_kind = normalize_text(annotated.get("cache_kind")).lower()
            if cache_kind in {
                "stage_reuse",
                "strict_stage_reuse",
                "normalized_stage_reuse",
                "relaxed_stage_reuse",
            }:
                self.num_stage_reuse_hits += 1
                if cache_kind == "normalized_stage_reuse":
                    self.num_normalized_stage_reuse_hits += 1
                elif cache_kind == "relaxed_stage_reuse":
                    self.num_relaxed_stage_reuse_hits += 1
            elif cache_kind == "post_tool_reply":
                self.num_post_tool_reply_hits += 1
            else:
                self.num_llm_cache_hits += 1
            if self._is_vllm_backend():
                self.num_vllm_requests_avoided += 1
        elif annotated.get("executed_on_vllm"):
            self.num_vllm_requests_executed += 1

        if annotated.get("configured_backend_is_vllm"):
            if annotated.get("served_by_vllm") is True:
                self.num_llm_requests_served_by_vllm += 1
            elif annotated.get("served_by_vllm") is False:
                self.num_llm_requests_not_served_by_vllm += 1
            else:
                self.num_llm_requests_unknown_vllm_provenance += 1

    def record_tool_stage(self, record: Dict[str, Any]):
        annotated = self.annotate_tool_stage(record)
        self.tool_stages.append(annotated)
        if annotated.get("cache_hit"):
            self.num_cache_hits += 1
            self.num_tool_cache_hits += 1
            cache_kind = normalize_text(annotated.get("cache_kind")).lower()
            if cache_kind == "normalized_tool_reuse":
                self.num_normalized_tool_cache_hits += 1
            elif cache_kind == "executor_exact_repeat":
                self.num_executor_repeat_hits += 1

    def to_payload(self) -> Dict[str, Any]:
        executed_llm_requests = [record for record in self.llm_requests if not record.get("cache_hit")]
        executed_vllm_requests = [record for record in self.llm_requests if record.get("executed_on_vllm") and not record.get("cache_hit")]
        executed_tool_stages = [record for record in self.tool_stages if record.get("executed")]

        total_prompt_tokens = sum(int(record.get("prompt_tokens") or 0) for record in executed_vllm_requests)
        total_completion_tokens = sum(int(record.get("completion_tokens") or 0) for record in executed_vllm_requests)
        total_prefill_tokens = total_prompt_tokens
        lm_only_solve_time_s = sum(float(record.get("request_latency_s") or 0.0) for record in executed_llm_requests)
        prefill_to_decode_ratio = None
        if total_completion_tokens:
            prefill_to_decode_ratio = total_prefill_tokens / total_completion_tokens

        return {
            "run": {
                "run_id": self.run_id,
                "instance_id": self.instance_id,
                "backend": self.backend,
                "model": self.model,
                "start_ts": self.start_ts,
                "end_ts": self.end_ts,
                "wall_solve_time_s": self.wall_solve_time_s,
                "lm_only_solve_time_s": lm_only_solve_time_s,
                "total_prompt_tokens": total_prompt_tokens,
                "total_completion_tokens": total_completion_tokens,
                "total_prefill_tokens": total_prefill_tokens,
                "prefill_to_decode_ratio": prefill_to_decode_ratio,
                "num_turns_context_trimmed": self.num_turns_context_trimmed,
                "num_context_retry_events": self.num_context_retry_events,
                "total_dropped_context_messages": self.total_dropped_context_messages,
                "num_llm_requests_executed": len(executed_llm_requests),
                "num_tool_stages_executed": len(executed_tool_stages),
            },
            "llm_requests": deepcopy(self.llm_requests),
            "tool_stages": deepcopy(self.tool_stages),
            "gpu": deepcopy(self.gpu_snapshot),
            "vllm_counters": deepcopy(self.vllm_snapshot),
            "cache": {
                "enabled": self.cache_enabled,
                "executor_repeat_enabled": self.executor_repeat_cache_enabled,
                "normalized_cache_key_version": self.normalized_cache_key_version,
                "num_cache_hits": self.num_cache_hits,
                "num_llm_cache_hits": self.num_llm_cache_hits,
                "num_exact_request_cache_hits": self.num_llm_cache_hits,
                "num_stage_reuse_hits": self.num_stage_reuse_hits,
                "num_tool_cache_hits": self.num_tool_cache_hits,
                "num_normalized_stage_reuse_hits": self.num_normalized_stage_reuse_hits,
                "num_relaxed_stage_reuse_hits": self.num_relaxed_stage_reuse_hits,
                "num_normalized_tool_cache_hits": self.num_normalized_tool_cache_hits,
                "num_post_tool_reply_hits": self.num_post_tool_reply_hits,
                "num_executor_repeat_hits": self.num_executor_repeat_hits,
                "num_vllm_requests_executed": self.num_vllm_requests_executed,
                "num_vllm_requests_avoided": self.num_vllm_requests_avoided,
            },
            "provenance": {
                "num_llm_requests_served_by_vllm": self.num_llm_requests_served_by_vllm,
                "num_llm_requests_not_observed_on_vllm_backend": self.num_llm_requests_not_served_by_vllm,
                "num_llm_requests_with_unknown_vllm_provenance": self.num_llm_requests_unknown_vllm_provenance,
            },
        }
