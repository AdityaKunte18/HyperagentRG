import json
import os
import warnings
from copy import deepcopy
from functools import lru_cache
from time import perf_counter, time

from autogen._pydantic import model_dump
from autogen.agentchat.conversable_agent import ConversableAgent
from hyperagent.pilot import HyperAgent
from hyperagent import prompts
from hyperagent.telemetry import (
    derive_post_tool_reply_signature,
    derive_normalized_stage_reuse_signature,
    derive_stage_reuse_signature,
    extract_llm_cache_settings,
    get_current_run_session,
    infer_agent_role,
    is_request_final_answer_turn,
    normalize_text,
    response_has_final_answer,
    response_to_text,
    sha256_json,
    sha256_text,
)


def _sanitize_openai_compatible_message(message):
    sanitized = deepcopy(message)
    role = sanitized.get("role")

    # vLLM's OpenAI-compatible server is stricter than hosted OpenAI and will
    # reject extra fields like `name` on user messages or empty `tool_calls`.
    sanitized.pop("name", None)
    if not sanitized.get("tool_calls"):
        sanitized.pop("tool_calls", None)
    if not sanitized.get("tool_responses"):
        sanitized.pop("tool_responses", None)
    if not sanitized.get("function_call"):
        sanitized.pop("function_call", None)
    if sanitized.get("tool_call_id") is None:
        sanitized.pop("tool_call_id", None)

    if role in {"system", "user"}:
        return {key: value for key, value in sanitized.items() if key in {"role", "content"}}
    if role == "assistant":
        return {
            key: value
            for key, value in sanitized.items()
            if key in {"role", "content", "function_call", "tool_calls"}
        }
    if role == "tool":
        return {
            key: value
            for key, value in sanitized.items()
            if key in {"role", "content", "tool_call_id"}
        }
    if role == "function":
        return {
            key: value
            for key, value in sanitized.items()
            if key in {"role", "content", "name"}
        }
    return sanitized


def _content_to_text(content):
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def _get_local_model_name():
    return os.environ.get("HYPERAGENT_LLM_MODEL")


def _get_context_budget():
    raw_context = os.environ.get("HYPERAGENT_LLM_MAX_CONTEXT")
    if raw_context:
        try:
            max_context = int(raw_context)
        except ValueError:
            max_context = 4096
    elif _get_local_model_name():
        max_context = 4096
    else:
        return None

    reserve_raw = os.environ.get("HYPERAGENT_LLM_RESERVED_OUTPUT_TOKENS", "512")
    try:
        reserve = int(reserve_raw)
    except ValueError:
        reserve = 512

    safety_margin_raw = os.environ.get("HYPERAGENT_LLM_CONTEXT_SAFETY_MARGIN", "64")
    try:
        safety_margin = max(0, int(safety_margin_raw))
    except ValueError:
        safety_margin = 64

    # Keep headroom for the completion plus a small buffer because vLLM's
    # chat-template accounting can be a few tokens higher than our estimate.
    budget = max_context - reserve - safety_margin
    return max(128, min(max_context, budget))


@lru_cache(maxsize=1)
def _load_local_tokenizer(model_name):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def _count_tokens(text: str) -> int:
    model_name = _get_local_model_name()
    if not model_name:
        return max(1, len(text) // 4)

    try:
        tokenizer = _load_local_tokenizer(model_name)
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return max(1, len(text) // 4)


def _message_token_count(message) -> int:
    parts = [message.get("role", "")]
    if "name" in message:
        parts.append(str(message["name"]))
    if "content" in message:
        parts.append(_content_to_text(message["content"]))
    if "function_call" in message:
        parts.append(json.dumps(message["function_call"], ensure_ascii=False))
    if "tool_calls" in message:
        parts.append(json.dumps(message["tool_calls"], ensure_ascii=False))
    if "tool_call_id" in message:
        parts.append(str(message["tool_call_id"]))
    return _count_tokens("\n".join(parts)) + 8


def _truncate_text_to_tokens(text: str, target_tokens: int) -> str:
    if target_tokens <= 0 or not text:
        return ""

    model_name = _get_local_model_name()
    if not model_name:
        approx_chars = max(64, target_tokens * 4)
        if len(text) <= approx_chars:
            return text
        head = int(approx_chars * 0.65)
        tail = max(32, approx_chars - head)
        return text[:head] + "\n...\n" + text[-tail:]

    try:
        tokenizer = _load_local_tokenizer(model_name)
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= target_tokens:
            return text
        if target_tokens < 64:
            return tokenizer.decode(token_ids[:target_tokens])
        head = max(1, int(target_tokens * 0.6))
        tail = max(1, target_tokens - head - 8)
        truncated = token_ids[:head]
        if tail > 0:
            truncated += tokenizer.encode("\n...\n", add_special_tokens=False)
            truncated += token_ids[-tail:]
        return tokenizer.decode(truncated)
    except Exception:
        approx_chars = max(64, target_tokens * 4)
        if len(text) <= approx_chars:
            return text
        head = int(approx_chars * 0.65)
        tail = max(32, approx_chars - head)
        return text[:head] + "\n...\n" + text[-tail:]


def _trim_messages_to_budget(messages, return_stats=False):
    budget = _get_context_budget()
    trim_stats = {
        "trimmed": False,
        "dropped_messages": 0,
    }
    if not budget:
        return (messages, trim_stats) if return_stats else messages

    trimmed = deepcopy(messages)
    total_tokens = sum(_message_token_count(message) for message in trimmed)
    if total_tokens <= budget:
        return (trimmed, trim_stats) if return_stats else trimmed

    non_system_indexes = [i for i, message in enumerate(trimmed) if message.get("role") != "system"]
    # First, trim oversized message bodies while preserving the latest turns.
    for index in non_system_indexes:
        if total_tokens <= budget:
            break
        message = trimmed[index]
        content = _content_to_text(message.get("content"))
        content_tokens = _count_tokens(content)
        if content_tokens <= 256:
            continue
        overflow = total_tokens - budget
        target_tokens = max(128, content_tokens - overflow - 32)
        message["content"] = _truncate_text_to_tokens(content, target_tokens)
        trim_stats["trimmed"] = True
        total_tokens = sum(_message_token_count(item) for item in trimmed)

    if total_tokens <= budget:
        return (trimmed, trim_stats) if return_stats else trimmed

    # Then drop the oldest non-system turns, while keeping recent context.
    keep_recent = 3
    removable_indexes = non_system_indexes[:-keep_recent] if len(non_system_indexes) > keep_recent else non_system_indexes[:-1]
    for index in removable_indexes:
        if total_tokens <= budget:
            break
        trimmed[index] = None
        trim_stats["trimmed"] = True
        trim_stats["dropped_messages"] += 1
        total_tokens = sum(_message_token_count(item) for item in trimmed if item is not None)

    trimmed = [message for message in trimmed if message is not None]

    if total_tokens <= budget:
        return (trimmed, trim_stats) if return_stats else trimmed

    # As a last resort, trim the final non-system message.
    for index in range(len(trimmed) - 1, -1, -1):
        if trimmed[index].get("role") == "system":
            continue
        content = _content_to_text(trimmed[index].get("content"))
        fixed_cost = total_tokens - _count_tokens(content)
        target_tokens = max(128, budget - fixed_cost - 16)
        trimmed[index]["content"] = _truncate_text_to_tokens(content, target_tokens)
        trim_stats["trimmed"] = True
        break

    return (trimmed, trim_stats) if return_stats else trimmed


def _extract_usage(response):
    usage = getattr(response, "usage", None)
    if usage is None and hasattr(response, "model_dump"):
        usage = response.model_dump().get("usage")
    if usage is None:
        return {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
        }

    if hasattr(usage, "model_dump"):
        usage = usage.model_dump()
    elif not isinstance(usage, dict):
        usage = {
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "total_tokens": getattr(usage, "total_tokens", None),
        }

    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
    }


def _generate_oai_reply_from_client_compatible(self, llm_client, messages, cache):
    session = get_current_run_session()
    all_messages = []
    for message in messages:
        tool_responses = message.get("tool_responses", [])
        if tool_responses:
            all_messages += [_sanitize_openai_compatible_message(item) for item in tool_responses]
            if message.get("role") != "tool":
                parent_message = {
                    key: message[key]
                    for key in message
                    if key != "tool_responses"
                }
                all_messages.append(_sanitize_openai_compatible_message(parent_message))
        else:
            all_messages.append(_sanitize_openai_compatible_message(message))

    all_messages, trim_stats = _trim_messages_to_budget(all_messages, return_stats=True)
    if session is not None:
        session.record_context_trim(
            trimmed=trim_stats["trimmed"],
            dropped_messages=trim_stats["dropped_messages"],
        )

    agent_context = {
        "agent_role": infer_agent_role(getattr(self, "name", None)),
        "intern_name": infer_agent_role(getattr(self, "name", None)).title(),
        "intern_name_or_agent_role": infer_agent_role(getattr(self, "name", None)).title(),
        "normalized_subgoal": "",
    }
    if session is not None:
        agent_context = session.resolve_agent_context(getattr(self, "name", None))

    request_index = session.next_request_index() if session is not None else None
    request_start_ts = time()
    request_started = perf_counter()
    request_chars = sum(len(normalize_text(message.get("content"))) for message in all_messages)
    sanitized_messages_hash = sha256_json(all_messages)
    request_final_answer_turn = is_request_final_answer_turn(all_messages)
    executed_on_vllm = "vllm" in ((session.backend if session is not None else "") or "").lower() or bool(_get_local_model_name())
    cache_settings = extract_llm_cache_settings(getattr(self, "llm_config", None), explicit_cache=cache)

    context = messages[-1].pop("context", None)
    llm_cache_key = None
    strict_stage_reuse_key = None
    normalized_stage_reuse_key = None
    relaxed_stage_reuse_key = None
    post_tool_reply_key = None
    cached_response = None
    stage_reuse_cache_kind = None
    if session is not None:
        llm_cache_key = session.llm_cache_key(
            agent_context=agent_context,
            sanitized_messages_hash=sanitized_messages_hash,
            is_final_answer_turn=request_final_answer_turn,
        )
        strict_stage_reuse_signature = derive_stage_reuse_signature(all_messages)
        strict_stage_reuse_key = session.stage_reuse_key(
            agent_context=agent_context,
            stage_signature=strict_stage_reuse_signature,
            is_final_answer_turn=request_final_answer_turn,
        )
        normalized_stage_reuse_signature = derive_normalized_stage_reuse_signature(all_messages)
        normalized_stage_reuse_key = session.normalized_stage_reuse_key(
            agent_context=agent_context,
            stage_signature=normalized_stage_reuse_signature,
            is_final_answer_turn=request_final_answer_turn,
        )
        relaxed_stage_reuse_key = session.relaxed_stage_reuse_key(
            agent_context=agent_context,
            stage_signature=normalized_stage_reuse_signature,
            is_final_answer_turn=request_final_answer_turn,
        )
        post_tool_reply_signature = derive_post_tool_reply_signature(all_messages)
        post_tool_reply_key = session.post_tool_reply_key(
            agent_context=agent_context,
            stage_signature=post_tool_reply_signature,
            is_final_answer_turn=request_final_answer_turn,
        )
        cached_response = session.lookup_llm_cache(llm_cache_key)

    if cached_response is not None:
        extracted_response = deepcopy(cached_response["response_payload"])
        if session is not None:
            session.record_llm_request(
                {
                    "request_index": request_index,
                    "backend": session.backend,
                    "model": session.model,
                    "agent_role": agent_context["agent_role"],
                    "intern_name": agent_context["intern_name"],
                    "normalized_subgoal": agent_context["normalized_subgoal"],
                    "is_final_answer_turn": cached_response.get("is_final_answer_turn", False),
                    "request_start_ts": request_start_ts,
                    "request_end_ts": request_start_ts,
                    "request_latency_s": 0.0,
                    "prompt_tokens": cached_response.get("prompt_tokens"),
                    "completion_tokens": cached_response.get("completion_tokens"),
                    "total_tokens": cached_response.get("total_tokens"),
                    "sanitized_messages_hash": sanitized_messages_hash,
                    "request_message_count": len(all_messages),
                    "request_chars": request_chars,
                    "response_chars": len(response_to_text(extracted_response)),
                    "cache_hit": True,
                    "cache_kind": "exact_request",
                    "stage_reuse_key": strict_stage_reuse_key,
                    "strict_stage_reuse_key": strict_stage_reuse_key,
                    "normalized_stage_reuse_key": normalized_stage_reuse_key,
                    "relaxed_stage_reuse_key": relaxed_stage_reuse_key,
                    "post_tool_reply_key": post_tool_reply_key,
                    "executed_on_vllm": executed_on_vllm,
                    "response_hash": cached_response.get("response_hash"),
                    **cache_settings,
                }
            )
            if agent_context["agent_role"] == "planner":
                session.update_delegation_from_text(extracted_response)
        return extracted_response

    cached_stage_response = None
    if session is not None:
        stage_reuse_cache_kind, cached_stage_response = session.lookup_any_stage_reuse(
            strict_key=strict_stage_reuse_key,
            normalized_key=normalized_stage_reuse_key,
            relaxed_key=relaxed_stage_reuse_key,
        )
    if cached_stage_response is not None:
        extracted_response = deepcopy(cached_stage_response["response_payload"])
        session.record_llm_request(
            {
                "request_index": request_index,
                "backend": session.backend,
                "model": session.model,
                "agent_role": agent_context["agent_role"],
                "intern_name": agent_context["intern_name"],
                "normalized_subgoal": agent_context["normalized_subgoal"],
                "is_final_answer_turn": cached_stage_response.get("is_final_answer_turn", False),
                "request_start_ts": request_start_ts,
                "request_end_ts": request_start_ts,
                "request_latency_s": 0.0,
                "prompt_tokens": cached_stage_response.get("prompt_tokens"),
                "completion_tokens": cached_stage_response.get("completion_tokens"),
                "total_tokens": cached_stage_response.get("total_tokens"),
                "sanitized_messages_hash": sanitized_messages_hash,
                "request_message_count": len(all_messages),
                "request_chars": request_chars,
                "response_chars": len(response_to_text(extracted_response)),
                "cache_hit": True,
                "cache_kind": stage_reuse_cache_kind,
                "stage_reuse_key": strict_stage_reuse_key,
                "strict_stage_reuse_key": strict_stage_reuse_key,
                "normalized_stage_reuse_key": normalized_stage_reuse_key,
                "relaxed_stage_reuse_key": relaxed_stage_reuse_key,
                "post_tool_reply_key": post_tool_reply_key,
                "cache_source_request_index": cached_stage_response.get("source_request_index"),
                "executed_on_vllm": executed_on_vllm,
                "response_hash": cached_stage_response.get("response_hash"),
                **cache_settings,
            }
        )
        if agent_context["agent_role"] == "planner":
            session.update_delegation_from_text(extracted_response)
        return extracted_response

    cached_post_tool_response = None
    if session is not None:
        cached_post_tool_response = session.lookup_post_tool_reply(post_tool_reply_key)
    if cached_post_tool_response is not None:
        extracted_response = deepcopy(cached_post_tool_response["response_payload"])
        session.record_llm_request(
            {
                "request_index": request_index,
                "backend": session.backend,
                "model": session.model,
                "agent_role": agent_context["agent_role"],
                "intern_name": agent_context["intern_name"],
                "normalized_subgoal": agent_context["normalized_subgoal"],
                "is_final_answer_turn": cached_post_tool_response.get("is_final_answer_turn", False),
                "request_start_ts": request_start_ts,
                "request_end_ts": request_start_ts,
                "request_latency_s": 0.0,
                "prompt_tokens": cached_post_tool_response.get("prompt_tokens"),
                "completion_tokens": cached_post_tool_response.get("completion_tokens"),
                "total_tokens": cached_post_tool_response.get("total_tokens"),
                "sanitized_messages_hash": sanitized_messages_hash,
                "request_message_count": len(all_messages),
                "request_chars": request_chars,
                "response_chars": len(response_to_text(extracted_response)),
                "cache_hit": True,
                "cache_kind": "post_tool_reply",
                "stage_reuse_key": strict_stage_reuse_key,
                "strict_stage_reuse_key": strict_stage_reuse_key,
                "normalized_stage_reuse_key": normalized_stage_reuse_key,
                "relaxed_stage_reuse_key": relaxed_stage_reuse_key,
                "post_tool_reply_key": post_tool_reply_key,
                "cache_source_request_index": cached_post_tool_response.get("source_request_index"),
                "executed_on_vllm": executed_on_vllm,
                "response_hash": cached_post_tool_response.get("response_hash"),
                **cache_settings,
            }
        )
        if agent_context["agent_role"] == "planner":
            session.update_delegation_from_text(extracted_response)
        return extracted_response

    backend_counters_before = session.capture_vllm_request_snapshot() if session is not None else None
    response = llm_client.create(
        context=context, messages=all_messages, cache=cache, agent=self
    )
    extracted_response = llm_client.extract_text_or_completion_object(response)[0]
    backend_counters_after = session.capture_vllm_request_snapshot() if session is not None else None

    if extracted_response is None:
        warnings.warn(f"Extracted_response from {response} is None.", UserWarning)
        return None

    if not isinstance(extracted_response, str) and hasattr(extracted_response, "model_dump"):
        extracted_response = model_dump(extracted_response)
    if isinstance(extracted_response, dict):
        if extracted_response.get("function_call"):
            extracted_response["function_call"]["name"] = self._normalize_name(
                extracted_response["function_call"]["name"]
            )
        for tool_call in extracted_response.get("tool_calls") or []:
            tool_call["function"]["name"] = self._normalize_name(tool_call["function"]["name"])
            if tool_call.get("id") is None:
                tool_call.pop("id")
            if tool_call.get("type") is None:
                tool_call.pop("type")

    response_usage = _extract_usage(response)
    response_hash = sha256_text(extracted_response) if isinstance(extracted_response, str) else sha256_json(extracted_response)
    request_end_ts = time()
    request_latency_s = max(0.0, perf_counter() - request_started)
    is_final_answer_turn = response_has_final_answer(extracted_response)

    if session is not None:
        record = {
            "request_index": request_index,
            "backend": session.backend,
            "model": session.model,
            "agent_role": agent_context["agent_role"],
            "intern_name": agent_context["intern_name"],
            "normalized_subgoal": agent_context["normalized_subgoal"],
            "is_final_answer_turn": is_final_answer_turn,
            "request_start_ts": request_start_ts,
            "request_end_ts": request_end_ts,
            "request_latency_s": request_latency_s,
            "prompt_tokens": response_usage["prompt_tokens"],
            "completion_tokens": response_usage["completion_tokens"],
            "total_tokens": response_usage["total_tokens"],
            "sanitized_messages_hash": sanitized_messages_hash,
            "request_message_count": len(all_messages),
            "request_chars": request_chars,
            "response_chars": len(response_to_text(extracted_response)),
            "cache_hit": False,
            "cache_kind": None,
            "stage_reuse_key": strict_stage_reuse_key,
            "strict_stage_reuse_key": strict_stage_reuse_key,
            "normalized_stage_reuse_key": normalized_stage_reuse_key,
            "relaxed_stage_reuse_key": relaxed_stage_reuse_key,
            "post_tool_reply_key": post_tool_reply_key,
            "executed_on_vllm": executed_on_vllm,
            "response_hash": response_hash,
            "backend_counters_delta": session.compute_vllm_request_delta(
                backend_counters_before,
                backend_counters_after,
            ),
            **cache_settings,
        }
        session.record_llm_request(record)
        session.store_llm_cache(
            llm_cache_key,
            {
                "response_payload": extracted_response,
                "prompt_tokens": response_usage["prompt_tokens"],
                "completion_tokens": response_usage["completion_tokens"],
                "total_tokens": response_usage["total_tokens"],
                "response_hash": response_hash,
                "is_final_answer_turn": is_final_answer_turn,
            },
        )
        session.store_stage_reuse_variants(
            strict_key=strict_stage_reuse_key,
            normalized_key=normalized_stage_reuse_key,
            relaxed_key=relaxed_stage_reuse_key,
            value={
                "response_payload": extracted_response,
                "prompt_tokens": response_usage["prompt_tokens"],
                "completion_tokens": response_usage["completion_tokens"],
                "total_tokens": response_usage["total_tokens"],
                "response_hash": response_hash,
                "is_final_answer_turn": is_final_answer_turn,
                "source_request_index": request_index,
            },
        )
        session.store_post_tool_reply(
            post_tool_reply_key,
            {
                "response_payload": extracted_response,
                "prompt_tokens": response_usage["prompt_tokens"],
                "completion_tokens": response_usage["completion_tokens"],
                "total_tokens": response_usage["total_tokens"],
                "response_hash": response_hash,
                "is_final_answer_turn": is_final_answer_turn,
                "source_request_index": request_index,
            },
        )
        if agent_context["agent_role"] == "planner":
            session.update_delegation_from_text(extracted_response)
    return extracted_response


ConversableAgent._generate_oai_reply_from_client = _generate_oai_reply_from_client_compatible

__all__ = ['HyperAgent']
