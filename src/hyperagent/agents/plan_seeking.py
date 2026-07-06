from autogen import UserProxyAgent, AssistantAgent, GroupChat, GroupChatManager, Agent, ConversableAgent
from autogen.agentchat.contrib.society_of_mind_agent import SocietyOfMindAgent
from autogen.code_utils import UNKNOWN, extract_code
from copy import deepcopy
from hyperagent.agents.llms import LocalLLM, OpenAILLM
from hyperagent.telemetry import (
    active_agent_scope,
    get_current_run_session,
    infer_agent_role,
    normalize_text,
    parse_tool_call_info,
    response_to_text,
    sha256_text,
)
from hyperagent.utils import extract_patch
from hyperagent.prompts.utils import react_prompt_message, react_exec_prompt_message
import os
import re
import time
from typing import Optional


PYTHON_ACTION_LANGUAGES = {"python", "py", "python3"}
SHELL_ACTION_LANGUAGES = {"bash", "sh", "shell"}
PLANNER_INTERN_PATTERN = re.compile(r"^Intern Name:\s*(.+)$", re.MULTILINE | re.IGNORECASE)
ACTION_MARKER_PATTERN = re.compile(
    r"(?:^|\n)(?:ReAct\s+Action|Action|React)\s*:\s*",
    re.IGNORECASE,
)
ACTION_TERMINATOR_PATTERN = re.compile(r"\n(?:Observation|Thought|Final Answer)\s*:\s*", re.IGNORECASE)


def _message_content(message):
    return message.get("content", "") if isinstance(message, dict) else ""


def _get_bound_run_session(agent) -> Optional[object]:
    return getattr(agent, "_hyperagent_run_session", None)


def _extract_action_segment(content):
    if not content:
        return ""

    matches = list(ACTION_MARKER_PATTERN.finditer(content))
    if not matches:
        return ""

    segment = content[matches[-1].end():]
    terminator = ACTION_TERMINATOR_PATTERN.search(segment)
    if terminator:
        segment = segment[:terminator.start()]
    return segment.strip()


def _known_code_blocks(content):
    if not content:
        return []
    return [
        (language.lower(), code)
        for language, code in extract_code(content)
        if language and language != UNKNOWN
    ]


def _action_code_blocks(content):
    action_segment = _extract_action_segment(content)
    if not action_segment:
        return []
    return _known_code_blocks(action_segment)


def _executor_action_code_blocks(code_extractor, content):
    action_segment = _extract_action_segment(content)
    if not action_segment:
        return []
    return code_extractor.extract_code_blocks(action_segment)


def _contains_python_tool_action(content):
    return any(
        language in PYTHON_ACTION_LANGUAGES and "_run(" in code
        for language, code in _action_code_blocks(content)
    )


def _contains_shell_action(content):
    return any(
        language in SHELL_ACTION_LANGUAGES and bool(code.strip())
        for language, code in _action_code_blocks(content)
    )


def _has_execution_observation(messages):
    return any(
        "exitcode:" in _message_content(message) and "Code output:" in _message_content(message)
        for message in messages[:-1]
    )


def _should_terminate_grounded_react_turn(messages, executable_action_checker):
    if not messages:
        return False

    content = _message_content(messages[-1])
    if "Final Answer:" not in content:
        return False

    if executable_action_checker(content):
        return False

    return _has_execution_observation(messages)


def _planner_requested_agent(content):
    if not content:
        return None

    match = PLANNER_INTERN_PATTERN.search(content)
    if not match:
        return None

    requested = match.group(1).strip().lower()
    if "navigator" in requested:
        return "navigator"
    if "editor" in requested:
        return "editor"
    if "executor" in requested:
        return "executor"
    return None


def _planner_can_terminate(message, llm_type, repo_dir=None):
    if message.get("name") != "Planner":
        return False

    content = _message_content(message)
    if "Final Answer" not in content:
        return False

    if llm_type == "patch":
        if not repo_dir:
            return False
        return bool(extract_patch(repo_dir).strip())

    return True


def _planner_followup_action(content):
    requested_agent = _planner_requested_agent(content)
    if requested_agent is not None:
        return requested_agent
    if _contains_shell_action(content):
        return "executor"
    if _contains_python_tool_action(content):
        return "editor"
    if "Final Answer" in content:
        return None
    return None


def _wrap_response_preparer_with_trace(response_preparer):
    def traced_response_preparer(agent, messages):
        if not hasattr(agent, "inner_monologue_history"):
            agent.inner_monologue_history = []
        agent.inner_monologue_history.append(
            {
                "invocation_index": len(agent.inner_monologue_history) + 1,
                "messages": deepcopy(messages),
            }
        )
        with active_agent_scope(getattr(agent, "name", None)):
            return response_preparer(agent, messages)

    return traced_response_preparer


def _autogen_llm_config(config_list):
    config = {"config_list": config_list}
    if isinstance(config_list, list):
        for entry in config_list:
            if isinstance(entry, dict) and "cache_seed" in entry:
                config["cache_seed"] = entry.get("cache_seed")
                break
    return config


class GroundedUserProxyAgent(UserProxyAgent):
    """A UserProxyAgent that forces ReAct agents to ground claims in real execution."""

    def __init__(self, *args, executable_action_checker, **kwargs):
        self._executable_action_checker = executable_action_checker
        super().__init__(*args, **kwargs)
        self.replace_reply_func(
            ConversableAgent.check_termination_and_human_reply,
            GroundedUserProxyAgent.check_termination_and_human_reply,
        )
        if self._code_execution_config is not False:
            if self._code_execution_config.get("executor") is not None:
                self.replace_reply_func(
                    ConversableAgent._generate_code_execution_reply_using_executor,
                    GroundedUserProxyAgent._generate_code_execution_reply_using_executor,
                )
            else:
                self.replace_reply_func(
                    ConversableAgent.generate_code_execution_reply,
                    GroundedUserProxyAgent.generate_code_execution_reply,
                )

    def _resolve_tool_stage_context(self, executor_name: str):
        if "docker" in executor_name:
            executor_kind = "docker"
        elif any(token in executor_name for token in ("ipython", "jupyter", "eice")):
            executor_kind = "jupyter"
        else:
            executor_kind = executor_name or "unknown"

        session = _get_bound_run_session(self) or get_current_run_session()
        agent_context = {
            "agent_role": infer_agent_role(self.name),
            "intern_name": infer_agent_role(self.name).title(),
            "intern_name_or_agent_role": infer_agent_role(self.name).title(),
            "normalized_subgoal": "",
        }
        if session is not None:
            agent_context = session.resolve_agent_context(self.name)
        return session, agent_context, executor_kind

    def _record_or_reuse_tool_stage(
        self,
        *,
        code_blocks,
        executor_name: str,
        execute_blocks,
    ):
        session, agent_context, executor_kind = self._resolve_tool_stage_context(executor_name)
        tool_info = parse_tool_call_info(code_blocks)
        normalized_interpreter_input = normalize_text(
            "\n\n".join(f"```{language}\n{code}\n```" for language, code in code_blocks)
        )
        normalized_interpreter_input_hash = sha256_text(normalized_interpreter_input)
        code_block_hash = sha256_text("\n\n".join(code for _, code in code_blocks))

        tool_stage_index = session.next_tool_stage_index() if session is not None else None
        tool_cache_key = None
        normalized_tool_cache_key = None
        executor_repeat_cache_key = None
        cached_tool_stage = None
        tool_cache_kind = None
        if session is not None:
            if tool_info["cacheable"]:
                tool_cache_key = session.tool_cache_key(
                    agent_context=agent_context,
                    tool_signature=tool_info["tool_signature"],
                    normalized_interpreter_input_hash=normalized_interpreter_input_hash,
                    code_block_hash=code_block_hash,
                )
                cached_tool_stage = session.lookup_tool_cache(tool_cache_key)
                if cached_tool_stage is not None:
                    tool_cache_kind = "tool_cache"

            if cached_tool_stage is None and tool_info["normalized_cacheable"]:
                normalized_tool_cache_key = session.normalized_tool_cache_key(
                    agent_context=agent_context,
                    tool_name=tool_info["normalized_tool_name"] or tool_info["tool_name"],
                    action_signature_hash=tool_info["action_signature_hash"],
                )
                cached_tool_stage = session.lookup_normalized_tool_cache(normalized_tool_cache_key)
                if cached_tool_stage is not None:
                    tool_cache_kind = "normalized_tool_reuse"

            if (
                cached_tool_stage is None
                and session.executor_repeat_cache_enabled
                and tool_info["executor_repeat_cacheable"]
            ):
                executor_repeat_cache_key = session.executor_repeat_cache_key(
                    agent_context=agent_context,
                    normalized_shell_block=tool_info["normalized_shell_block"],
                )
                cached_tool_stage = session.lookup_executor_repeat_cache(executor_repeat_cache_key)
                if cached_tool_stage is not None:
                    tool_cache_kind = "executor_exact_repeat"

        if cached_tool_stage is not None:
            observation = cached_tool_stage["observation"]
            session.record_tool_stage(
                {
                    "tool_stage_index": tool_stage_index,
                    "agent_role": agent_context["agent_role"],
                    "intern_name": agent_context["intern_name"],
                    "normalized_subgoal": agent_context["normalized_subgoal"],
                    "executor_kind": executor_kind,
                    "tool_signature": tool_info["tool_signature"],
                    "normalized_interpreter_input_hash": normalized_interpreter_input_hash,
                    "code_block_hash": code_block_hash,
                    "tool_stage_start_ts": None,
                    "tool_stage_end_ts": None,
                    "tool_stage_latency_s": 0.0,
                    "success": cached_tool_stage.get("success", True),
                    "observation_hash": sha256_text(observation),
                    "observation_chars": len(response_to_text(observation)),
                    "read_only_tool_stage": tool_info["read_only_tool_stage"],
                    "cache_hit": True,
                    "cache_kind": tool_cache_kind,
                    "executed": False,
                    "action_signature_hash": tool_info["action_signature_hash"],
                }
            )
            return True, observation

        start_time = time.perf_counter()
        start_ts = time.time()
        success, observation = execute_blocks()
        latency_s = max(0.0, time.perf_counter() - start_time)
        end_ts = time.time()

        if session is not None:
            session.record_tool_stage(
                {
                    "tool_stage_index": tool_stage_index,
                    "agent_role": agent_context["agent_role"],
                    "intern_name": agent_context["intern_name"],
                    "normalized_subgoal": agent_context["normalized_subgoal"],
                    "executor_kind": executor_kind,
                    "tool_signature": tool_info["tool_signature"],
                    "normalized_interpreter_input_hash": normalized_interpreter_input_hash,
                    "code_block_hash": code_block_hash,
                    "tool_stage_start_ts": start_ts,
                    "tool_stage_end_ts": end_ts,
                    "tool_stage_latency_s": latency_s,
                    "success": success,
                    "observation_hash": sha256_text(observation),
                    "observation_chars": len(response_to_text(observation)),
                    "read_only_tool_stage": tool_info["read_only_tool_stage"],
                    "cache_hit": False,
                    "cache_kind": None,
                    "executed": True,
                    "action_signature_hash": tool_info["action_signature_hash"],
                }
            )
            cached_tool_value = {
                "observation": observation,
                "success": success,
            }
            if tool_cache_key is not None:
                session.store_tool_cache(
                    tool_cache_key,
                    cached_tool_value,
                )
            if normalized_tool_cache_key is not None:
                session.store_normalized_tool_cache(
                    normalized_tool_cache_key,
                    cached_tool_value,
                )
            if executor_repeat_cache_key is not None:
                session.store_executor_repeat_cache(
                    executor_repeat_cache_key,
                    cached_tool_value,
                )

        return True, observation

    def check_termination_and_human_reply(self, messages=None, sender=None, config=None):
        if self.human_input_mode != "NEVER":
            return super().check_termination_and_human_reply(messages=messages, sender=sender, config=config)

        if messages is None:
            messages = self._oai_messages[sender] if sender else []

        if not messages:
            return False, None

        if self._consecutive_auto_reply_counter[sender] >= self._max_consecutive_auto_reply_dict[sender]:
            self._consecutive_auto_reply_counter[sender] = 0
            return True, None

        if _should_terminate_grounded_react_turn(messages, self._executable_action_checker):
            self._consecutive_auto_reply_counter[sender] = 0
            return True, None

        self._consecutive_auto_reply_counter[sender] += 1
        return False, None

    def generate_code_execution_reply(self, messages=None, sender=None, config=None):
        code_execution_config = config if config is not None else self._code_execution_config
        if code_execution_config is False:
            return False, None
        if messages is None:
            messages = self._oai_messages[sender]

        if not messages or not self._executable_action_checker(_message_content(messages[-1])):
            return False, None

        last_n_messages = code_execution_config.pop("last_n_messages", "auto")
        if not (isinstance(last_n_messages, (int, float)) and last_n_messages >= 0) and last_n_messages != "auto":
            raise ValueError("last_n_messages must be either a non-negative integer, or the string 'auto'.")

        if last_n_messages == "auto":
            messages_to_scan = 0
            for i in range(len(messages)):
                message = messages[-(i + 1)]
                if "role" not in message:
                    break
                if message["role"] != "user":
                    break
                messages_to_scan += 1
        else:
            messages_to_scan = last_n_messages

        for i in range(min(len(messages), messages_to_scan)):
            message = messages[-(i + 1)]
            content = message.get("content")
            if not content:
                continue

            action_segment = _extract_action_segment(content)
            if not action_segment:
                continue
            code_blocks = extract_code(action_segment)
            if len(code_blocks) == 1 and code_blocks[0][0] == UNKNOWN:
                continue

            executor = code_execution_config.get("executor")
            executor_name = executor.__class__.__name__.lower() if executor is not None else ""
            def execute_blocks():
                exitcode, logs = self.execute_code_blocks(code_blocks)
                exitcode2str = "execution succeeded" if exitcode == 0 else "execution failed"
                return exitcode == 0, f"exitcode: {exitcode} ({exitcode2str})\nCode output: {logs}"

            code_execution_config["last_n_messages"] = last_n_messages
            return self._record_or_reuse_tool_stage(
                code_blocks=code_blocks,
                executor_name=executor_name,
                execute_blocks=execute_blocks,
            )

        code_execution_config["last_n_messages"] = last_n_messages
        return False, None

    def _generate_code_execution_reply_using_executor(self, messages=None, sender=None, config=None):
        if config is not None:
            raise ValueError("config is not supported for _generate_code_execution_reply_using_executor.")
        if self._code_execution_config is False:
            return False, None
        if messages is None:
            messages = self._oai_messages[sender]
        if not messages or not self._executable_action_checker(_message_content(messages[-1])):
            return False, None

        last_n_messages = self._code_execution_config.get("last_n_messages", "auto")
        if not (isinstance(last_n_messages, (int, float)) and last_n_messages >= 0) and last_n_messages != "auto":
            raise ValueError("last_n_messages must be either a non-negative integer, or the string 'auto'.")

        num_messages_to_scan = last_n_messages
        if last_n_messages == "auto":
            num_messages_to_scan = 0
            for message in reversed(messages):
                if "role" not in message or message["role"] != "user":
                    break
                num_messages_to_scan += 1

        num_messages_to_scan = min(len(messages), num_messages_to_scan)
        messages_to_scan = messages[-num_messages_to_scan:]
        executor_name = self._code_executor.__class__.__name__.lower() if getattr(self, "_code_executor", None) is not None else "unknown"

        for message in reversed(messages_to_scan):
            content = message.get("content")
            if not content:
                continue
            extracted_blocks = _executor_action_code_blocks(self._code_executor.code_extractor, content)
            if len(extracted_blocks) == 0:
                continue

            code_blocks = [(block.language, block.code) for block in extracted_blocks]

            def execute_blocks():
                code_result = self._code_executor.execute_code_blocks(extracted_blocks)
                exitcode2str = "execution succeeded" if code_result.exit_code == 0 else "execution failed"
                return (
                    code_result.exit_code == 0,
                    f"exitcode: {code_result.exit_code} ({exitcode2str})\nCode output: {code_result.output}",
                )

            return self._record_or_reuse_tool_stage(
                code_blocks=code_blocks,
                executor_name=executor_name,
                execute_blocks=execute_blocks,
            )

        return False, None

def load_summarizer():
    system_prompt = "You're a helpful assistant"
    if os.environ.get("HYPERAGENT_LLM_MODEL"):
        config = {
            "model": os.environ["HYPERAGENT_LLM_MODEL"],
            "system_prompt": system_prompt,
            "max_tokens": 128000,
            "base_url": os.environ.get("HYPERAGENT_LLM_BASE_URL"),
            "api_key": os.environ.get("HYPERAGENT_LLM_API_KEY", "EMPTY"),
        }
        return OpenAILLM(config)
    if os.environ.get("TOGETHER_API_KEY"):
        config = {
            "model": "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
            "system_prompt": system_prompt,
            "max_tokens": 128000,
        }
        return LocalLLM(config)
    if os.environ.get("OPENAI_API_KEY"):
        config = {
            "model": "gpt-4o-mini",
            "system_prompt": system_prompt,
            "max_tokens": 128000,
        }
        return OpenAILLM(config)
    raise RuntimeError(
        "No summarizer backend is configured. Set HYPERAGENT_LLM_MODEL for a local "
        "OpenAI-compatible server such as vLLM, TOGETHER_API_KEY for Together, or "
        "OPENAI_API_KEY for OpenAI."
    )

def load_agent_navigator(
    llm_config,
    jupyter_executor,
    sys_prompt,
    summarizer
):
    def response_preparer(self, messages):
        plain_messages = [message["content"] for message in messages]
        query = plain_messages[0].split("Query: ")[-1].strip()
        analysis = summarizer(f"Contexts: {' '.join(plain_messages[1:-1])}. Selectively choose the right context and answer the following `{query}`. You should remain the key code snippets.")
        analysis += plain_messages[-1].replace("Final Answer:", "")
        return analysis
    
    navigator_assistant = AssistantAgent(
        "Inner-Navigator-Assistant",
        system_message=sys_prompt,
        llm_config=_autogen_llm_config(llm_config),
        human_input_mode="NEVER",
    )
    
    navigator_interpreter = GroundedUserProxyAgent(
        name="Navigator Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={
            "executor": jupyter_executor,
        },
        human_input_mode="NEVER",
        default_auto_reply=(
            "Observation: No executable tool call was run. Reply with a single "
            "`Action:` code block that calls the preloaded tools, and wait for the "
            "real observation before giving Final Answer."
        ),
        executable_action_checker=_contains_python_tool_action,
    )
    
    groupchat_nav = GroupChat(
        agents=[navigator_assistant, navigator_interpreter],
        messages=[],
        speaker_selection_method="round_robin", 
        allow_repeat_speaker=False,
        max_round=15,
    )
    
    manager_nav = GroupChatManager(
        groupchat=groupchat_nav,
        name="Navigator Manager",
        llm_config=_autogen_llm_config(llm_config),
        max_consecutive_auto_reply=0
    )
    
    navigator = SocietyOfMindAgent(
        "Navigator",
        chat_manager=manager_nav,
        llm_config=_autogen_llm_config(llm_config),
        response_preparer=_wrap_response_preparer_with_trace(response_preparer),
    )
    navigator.inner_monologue_history = []
    
    navigator.register_hook(
        "process_last_received_message",
        lambda content: react_prompt_message(content),
    )
    return navigator

def load_agent_editor(
    llm_config,
    jupyter_executor,
    sys_prompt,
    repo_dir
):
    def response_preparer(self, messages):
        plain_messages = [message["content"] for message in messages]
        query = plain_messages[0].split("Query: ")[-1].strip()
        # analysis = summarizer(f"Summarize the analysis for following {query} in the codebase. Analysis: {' '.join(plain_messages[1:-1])}")
        analysis = f"Here is the current edit patch: {extract_patch(repo_dir)}"
        analysis += plain_messages[-1].replace("Final Answer:", "")
        return analysis
    
    editor_assistant = AssistantAgent(
        "Inner-Editor-Assistant",
        system_message=sys_prompt,
        llm_config=_autogen_llm_config(llm_config),
        human_input_mode="NEVER",
    )
    
    editor_interpreter = GroundedUserProxyAgent(
        name="Editor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={
            "executor": jupyter_executor,
        },
        human_input_mode="NEVER",
        default_auto_reply=(
            "Observation: No executable edit action was run. Reply with a single "
            "`Action:` code block that opens files with open_file_gen._run(...) or "
            "edits with editor._run(...), and wait for the real observation before "
            "claiming the patch was applied."
        ),
        executable_action_checker=_contains_python_tool_action,
    )
    
    groupchat_edit = GroupChat(
        agents=[editor_assistant, editor_interpreter],
        messages=[],
        speaker_selection_method="round_robin", 
        allow_repeat_speaker=False,
        max_round=15,
    )
    
    manager_edit = GroupChatManager(
        groupchat=groupchat_edit,
        name="Editor Manager",
        llm_config=_autogen_llm_config(llm_config),
        max_consecutive_auto_reply=0
    )
    
    editor = SocietyOfMindAgent(
        "Editor",
        chat_manager=manager_edit,
        llm_config=_autogen_llm_config(llm_config),
        response_preparer=_wrap_response_preparer_with_trace(response_preparer),
    )
    editor.inner_monologue_history = []
    
    editor.register_hook(
        "process_last_received_message",
        lambda content: react_prompt_message(content),
    )
    return editor

def load_agent_executor(
    llm_config,
    docker_executor,
    sys_prompt,
    summarizer
):
    def response_preparer(self, messages):
        plain_messages = [message["content"] for message in messages]
        query = plain_messages[0].split("Query: ")[-1].strip()
        analysis = ""
        analysis = summarizer(f"Summarize the bash code execution for following {query} in the codebase, notes that give the key observations. Execution: {' '.join(plain_messages[1:-1])}")
        analysis += plain_messages[-1].replace("Final Answer:", "")
        return plain_messages[-1].replace("Final Answer:", "")
    
    executor_assistant = AssistantAgent(
        "Inner-Executor-Assistant",
        system_message=sys_prompt,
        llm_config=_autogen_llm_config(llm_config),
        human_input_mode="NEVER",
    )
    
    executor_interpreter = GroundedUserProxyAgent(
        name="Executor Interpreter",
        is_termination_msg=lambda _: False,
        llm_config=False,
        code_execution_config={
            "executor": docker_executor,
        },
        human_input_mode="NEVER",
        default_auto_reply=(
            "Observation: No executable bash action was run. Reply with a single "
            "`Action:` bash block, then wait for the real command output before "
            "giving Final Answer."
        ),
        executable_action_checker=_contains_shell_action,
    )
    
    groupchat_exec = GroupChat(
        agents=[executor_assistant, executor_interpreter],
        messages=[],
        speaker_selection_method="round_robin", 
        allow_repeat_speaker=False,
        max_round=15,
    )
    
    manager_exec = GroupChatManager(
        groupchat=groupchat_exec,
        name="Executor Manager",
        llm_config=_autogen_llm_config(llm_config),
        max_consecutive_auto_reply=0
    )
    
    executor = SocietyOfMindAgent(
        "Executor",
        chat_manager=manager_exec,
        llm_config=_autogen_llm_config(llm_config),
        response_preparer=_wrap_response_preparer_with_trace(response_preparer),
    )
    executor.inner_monologue_history = []
    
    executor.register_hook(
        "process_last_received_message",
        lambda content: react_exec_prompt_message(content),
    )
    return executor

def load_agent_planner(system_plan, llm_config):
    
    planner = ConversableAgent(
        "Planner",
        system_message=system_plan,
        llm_config=_autogen_llm_config(llm_config),
        code_execution_config=False,
        human_input_mode="NEVER",
    )
    
    return planner

def load_manager(user_proxy, planner, navigator, editor, executor, llm_config, repo_dir=None):
    def custom_speaker_selection_func(last_speaker: Agent, groupchat: GroupChat):
        """Define a customized speaker selection function.
        A recommended way is to define a transition for each speaker in the groupchat.

        Returns:
            Return an `Agent` class or a string from ['auto', 'manual', 'random', 'round_robin'] to select a default method to use.
        """
        messages = groupchat.messages
        last_content = _message_content(messages[-1]) if messages else ""
        planner_followup = _planner_followup_action(last_content) if last_speaker == planner else None
        if llm_config["type"] == "patch":
            if last_speaker is user_proxy:
                return planner
            elif planner_followup == "navigator":
                return navigator
            elif planner_followup == "editor":
                return editor
            elif planner_followup == "executor":
                return executor
            elif last_speaker is planner:
                return None
            else:
                return planner
        else:
            if last_speaker is user_proxy:
                return planner
            elif planner_followup == "navigator":
                return navigator
            elif planner_followup == "executor":
                return executor
            elif last_speaker is planner:
                return None
            else:
                return planner
            
    groupchat = GroupChat(agents=[navigator, editor, executor, planner], messages=[], max_round=20, speaker_selection_method=custom_speaker_selection_func)
    
    def stop_condition(msg):
        return _planner_can_terminate(msg, llm_config.get("type"), repo_dir=repo_dir)
    manager = GroupChatManager(
        name="hyperagent",
        groupchat=groupchat,
        llm_config=_autogen_llm_config(llm_config["plan"]),
        is_termination_msg=lambda msg: stop_condition(msg),
    )
    return manager
