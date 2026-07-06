from typing import Any
from openai import OpenAI, AzureOpenAI
from transformers import AutoTokenizer, AutoConfig
from groq import Groq
import os
from time import perf_counter, time

from hyperagent.telemetry import (
    derive_post_tool_reply_signature,
    derive_normalized_stage_reuse_signature,
    derive_stage_reuse_signature,
    extract_llm_cache_settings,
    get_active_agent_scope,
    get_current_run_session,
    is_request_final_answer_turn,
    response_has_final_answer,
    response_to_text,
    sha256_json,
    sha256_text,
)


def get_local_llm_base_url() -> str | None:
    return os.environ.get("HYPERAGENT_LLM_BASE_URL")


def get_local_llm_api_key() -> str:
    return os.environ.get("HYPERAGENT_LLM_API_KEY", "EMPTY")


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

def truncate_tokens_hf(string: str, encoding_name: str) -> str:
    """Truncates a text string based on max number of tokens."""
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct")
    max_tokens = AutoConfig.from_pretrained("meta-llama/Meta-Llama-3-8B-Instruct").max_position_embeddings
    encoded_string = tokenizer.encode(string, return_tensors="pt")
    num_tokens = len(encoded_string[0])

    if num_tokens > max_tokens:
        string = tokenizer.decode(encoded_string[0][-max_tokens+1000:])

    return string

class LLM:
    def __init__(self, config):
        self.system_prompt = config["system_prompt"]
        self.config = config
    
    def __call__(self, *args: Any, **kwds: Any) -> Any:
        pass

class GroqLLM(LLM):
    def __init__(self, config):
        super().__init__(config)
        self.client = Groq(
            api_key=os.environ["GROQ_API_KEY"],
        )
    
    def __call__(self, prompt: str):
        response = self.client.chat.completions.create(
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            model = self.config["model"],
        )
        return response.choices[0].message.content


class LocalLLM(LLM):
    def __init__(self, config):
        super().__init__(config)
        openai_api_key = os.environ.get("TOGETHER_API_KEY")
        if not openai_api_key:
            raise RuntimeError(
                "TOGETHER_API_KEY is required to use LocalLLM with the Together API. "
                "Set TOGETHER_API_KEY or use a different LLM backend."
            )
        openai_api_base = "https://api.together.xyz"
        # openai_api_base = "http://localhost:8004/v1"
        # openai_api_key="token-abc123"


        self.client = OpenAI(
            api_key=openai_api_key,
            base_url=openai_api_base,
        )

    def __call__(self, prompt: str):
        prompt = truncate_tokens_hf(prompt, encoding_name=self.config["model"])
        response = self.client.chat.completions.create(
            temperature=0,
            model=self.config["model"],
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=None
        )
        return response.choices[0].message.content
    

class OpenAILLM(LLM):
    def __init__(self, config):
        super().__init__(config)
        if "openai_api_key" in config:
            openai_api_key = config["openai_api_key"]
        elif "api_key" in config:
            openai_api_key = config["api_key"]
        elif get_local_llm_base_url():
            openai_api_key = get_local_llm_api_key()
        elif "OPENAI_API_KEY" in os.environ:
            openai_api_key = os.environ["OPENAI_API_KEY"]
        else:
            assert False, "OpenAI API key not found"
        self.client = OpenAI(
            api_key=openai_api_key,
            base_url=config.get("base_url", get_local_llm_base_url()),
        )

    def __call__(self, prompt: str):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": prompt},
        ]
        session = get_current_run_session()
        agent_name = self.config.get("agent_role") or get_active_agent_scope() or "summarizer"
        agent_context = None
        llm_cache_key = None
        strict_stage_reuse_key = None
        normalized_stage_reuse_key = None
        relaxed_stage_reuse_key = None
        post_tool_reply_key = None
        request_index = None
        request_start_ts = time()
        request_started = perf_counter()
        request_chars = sum(len(message["content"] or "") for message in messages)
        request_message_hash = sha256_json(messages)
        executed_on_vllm = "vllm" in ((session.backend if session is not None else "") or "").lower()
        cache_settings = extract_llm_cache_settings(self.config)
        stage_reuse_cache_kind = None

        if session is not None:
            agent_context = session.resolve_agent_context(agent_name)
            request_index = session.next_request_index()
            request_final_answer_turn = is_request_final_answer_turn(messages)
            llm_cache_key = session.llm_cache_key(
                agent_context=agent_context,
                sanitized_messages_hash=request_message_hash,
                is_final_answer_turn=request_final_answer_turn,
            )
            strict_stage_reuse_signature = derive_stage_reuse_signature(messages)
            strict_stage_reuse_key = session.stage_reuse_key(
                agent_context=agent_context,
                stage_signature=strict_stage_reuse_signature,
                is_final_answer_turn=request_final_answer_turn,
            )
            normalized_stage_reuse_signature = derive_normalized_stage_reuse_signature(messages)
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
            post_tool_reply_signature = derive_post_tool_reply_signature(messages)
            post_tool_reply_key = session.post_tool_reply_key(
                agent_context=agent_context,
                stage_signature=post_tool_reply_signature,
                is_final_answer_turn=request_final_answer_turn,
            )
            cached_response = session.lookup_llm_cache(llm_cache_key)
            if cached_response is not None:
                content = cached_response["response_payload"]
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
                        "sanitized_messages_hash": request_message_hash,
                        "request_message_count": len(messages),
                        "request_chars": request_chars,
                        "response_chars": len(response_to_text(content)),
                        "cache_hit": True,
                        "cache_kind": "exact_request",
                        "stage_reuse_key": strict_stage_reuse_key,
                        "strict_stage_reuse_key": strict_stage_reuse_key,
                        "normalized_stage_reuse_key": normalized_stage_reuse_key,
                        "relaxed_stage_reuse_key": relaxed_stage_reuse_key,
                        "post_tool_reply_key": post_tool_reply_key,
                        "executed_on_vllm": executed_on_vllm,
                        "response_hash": cached_response.get("response_hash"),
                        "backend_counters_delta": session.compute_vllm_request_delta(None, None),
                        **cache_settings,
                    }
                )
                return content
            stage_reuse_cache_kind, cached_stage_response = session.lookup_any_stage_reuse(
                strict_key=strict_stage_reuse_key,
                normalized_key=normalized_stage_reuse_key,
                relaxed_key=relaxed_stage_reuse_key,
            )
            if cached_stage_response is not None:
                content = cached_stage_response["response_payload"]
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
                        "sanitized_messages_hash": request_message_hash,
                        "request_message_count": len(messages),
                        "request_chars": request_chars,
                        "response_chars": len(response_to_text(content)),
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
                        "backend_counters_delta": session.compute_vllm_request_delta(None, None),
                        **cache_settings,
                    }
                )
                return content
            cached_post_tool_reply = session.lookup_post_tool_reply(post_tool_reply_key)
            if cached_post_tool_reply is not None:
                content = cached_post_tool_reply["response_payload"]
                session.record_llm_request(
                    {
                        "request_index": request_index,
                        "backend": session.backend,
                        "model": session.model,
                        "agent_role": agent_context["agent_role"],
                        "intern_name": agent_context["intern_name"],
                        "normalized_subgoal": agent_context["normalized_subgoal"],
                        "is_final_answer_turn": cached_post_tool_reply.get("is_final_answer_turn", False),
                        "request_start_ts": request_start_ts,
                        "request_end_ts": request_start_ts,
                        "request_latency_s": 0.0,
                        "prompt_tokens": cached_post_tool_reply.get("prompt_tokens"),
                        "completion_tokens": cached_post_tool_reply.get("completion_tokens"),
                        "total_tokens": cached_post_tool_reply.get("total_tokens"),
                        "sanitized_messages_hash": request_message_hash,
                        "request_message_count": len(messages),
                        "request_chars": request_chars,
                        "response_chars": len(response_to_text(content)),
                        "cache_hit": True,
                        "cache_kind": "post_tool_reply",
                        "stage_reuse_key": strict_stage_reuse_key,
                        "strict_stage_reuse_key": strict_stage_reuse_key,
                        "normalized_stage_reuse_key": normalized_stage_reuse_key,
                        "relaxed_stage_reuse_key": relaxed_stage_reuse_key,
                        "post_tool_reply_key": post_tool_reply_key,
                        "cache_source_request_index": cached_post_tool_reply.get("source_request_index"),
                        "executed_on_vllm": executed_on_vllm,
                        "response_hash": cached_post_tool_reply.get("response_hash"),
                        "backend_counters_delta": session.compute_vllm_request_delta(None, None),
                        **cache_settings,
                    }
                )
                return content

        backend_counters_before = session.capture_vllm_request_snapshot() if session is not None else None
        response = self.client.chat.completions.create(
            temperature=0,
            model=self.config["model"],
            messages=messages,
        )
        content = response.choices[0].message.content
        backend_counters_after = session.capture_vllm_request_snapshot() if session is not None else None

        if session is not None:
            usage = _extract_usage(response)
            response_hash = sha256_text(content)
            session.record_llm_request(
                {
                    "request_index": request_index,
                    "backend": session.backend,
                    "model": session.model,
                    "agent_role": agent_context["agent_role"],
                    "intern_name": agent_context["intern_name"],
                    "normalized_subgoal": agent_context["normalized_subgoal"],
                    "is_final_answer_turn": response_has_final_answer(content),
                    "request_start_ts": request_start_ts,
                    "request_end_ts": time(),
                    "request_latency_s": max(0.0, perf_counter() - request_started),
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "sanitized_messages_hash": request_message_hash,
                    "request_message_count": len(messages),
                    "request_chars": request_chars,
                    "response_chars": len(response_to_text(content)),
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
            )
            session.store_llm_cache(
                llm_cache_key,
                {
                    "response_payload": content,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "response_hash": response_hash,
                    "is_final_answer_turn": response_has_final_answer(content),
                },
            )
            session.store_stage_reuse_variants(
                strict_key=strict_stage_reuse_key,
                normalized_key=normalized_stage_reuse_key,
                relaxed_key=relaxed_stage_reuse_key,
                value={
                    "response_payload": content,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "response_hash": response_hash,
                    "is_final_answer_turn": response_has_final_answer(content),
                    "source_request_index": request_index,
                },
            )
            session.store_post_tool_reply(
                post_tool_reply_key,
                {
                    "response_payload": content,
                    "prompt_tokens": usage["prompt_tokens"],
                    "completion_tokens": usage["completion_tokens"],
                    "total_tokens": usage["total_tokens"],
                    "response_hash": response_hash,
                    "is_final_answer_turn": response_has_final_answer(content),
                    "source_request_index": request_index,
                },
            )

        return content


class AzureLLM(LLM):
    def __init__(self, config):
        super().__init__(config)
        if "openai_api_key" in config:
            openai_api_key = config["openai_api_key"]
        elif "OPENAI_API_KEY" in os.environ:
            openai_api_key = os.environ["OPENAI_API_KEY"]
        else:
            assert False, "OpenAI API key not found"

        self.client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_ENDPOINT_GPT35"] if "gpt35" in self.config["model"] else os.environ["AZURE_ENDPOINT_GPT4"],
            api_key=openai_api_key,
            api_version=os.environ["API_VERSION"],
            azure_deployment="ai4code-research-gpt4o"
        )

    def __call__(self, prompt: str):
        # prompt = truncate_tokens(prompt, encoding_name=self.config["model"], max_length=self.config["max_tokens"])
        response = self.client.chat.completions.create(
            temperature=0,
            model=self.config["model"],
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ]
        )
        return response.choices[0].message.content

class VLLM(LLM):
    def __init__(self, config):
        super().__init__(config)
        try:
            from vllm import LLM as vLLM
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "vllm is required only when using the VLLM backend. "
                "Install a working vllm stack or choose a different LLM backend."
            ) from exc
        self.client = vLLM(
            model = config["model"], 
            tensor_parallel_size = 2,
        )
        self.system_prompt = config["system_prompt"]
    
    def __call__(self, prompt: str):
        composed_prompt = f"{self.system_prompt} {prompt}"
        response = self.client.generate(composed_prompt)
        return response[0].outputs[0].text
    
    
if __name__ == "__main__":
    config = {
        "model": "gradientai/Llama-3-8B-Instruct-Gradient-1048k",
        "system_prompt": "Being an helpful AI, I will help you with your queries. Please ask me anything."
    }
    llm = VLLM(config)
    llm("How to create a new column in pandas dataframe?")
