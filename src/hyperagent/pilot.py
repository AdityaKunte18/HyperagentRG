import warnings
import json
import subprocess
import os
from datetime import datetime
from pathlib import Path
from typing import Optional
from autogen import UserProxyAgent
from hyperagent.utils import (
    clone_repo,
    check_local_or_remote,
    setup_logger,
    extract_patch,
    _reset_repo_checkout,
)
from hyperagent.agents.plan_seeking import load_agent_navigator, load_agent_editor, load_agent_executor, load_summarizer, load_agent_planner, load_manager
from hyperagent.agents.plan_seeking import _planner_can_terminate
from hyperagent.prompts import navigator as navigator_prompts
from hyperagent.prompts import editor as editor_prompts
from hyperagent.prompts import executor as executor_prompts
from hyperagent.prompts import planner as planner_prompts
from hyperagent.build import initialize_tools
from hyperagent.constants import (
    DEFAULT_VERBOSE_LEVEL,
    DEFAULT_LLM_CONFIGS,
    DEFAULT_TRAJECTORIES_PATH,
    DEFAULT_IMAGE_NAME,
    DEFAULT_PATCHES_DIR,
    get_backend_name_from_llm_configs,
    get_model_name_from_llm_configs,
)
from hyperagent.telemetry import RunMetricsSession, reset_current_run_session, set_current_run_session
        
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

logger = setup_logger()


def _json_dump(data):
    return json.dumps(data, indent=2, ensure_ascii=False, default=str)


def _slugify_agent_name(name: str) -> str:
    return name.lower().replace(" ", "_")


def _collect_inner_monologue_histories(system):
    histories = {}
    try:
        groupchat = getattr(system, "groupchat", None)
        if groupchat is None:
            return histories

        for agent in getattr(groupchat, "agents", []):
            history = getattr(agent, "inner_monologue_history", None)
            if history:
                histories[_slugify_agent_name(agent.name)] = history
    except Exception:
        return {}

    return histories


def _collect_groupchat_messages(system):
    try:
        groupchat = getattr(system, "groupchat", None)
        if groupchat is None:
            return []
        return getattr(groupchat, "messages", []) or []
    except Exception:
        return []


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


def _get_primary_base_url(llm_configs):
    for role in ("plan", "edit", "nav", "exec"):
        config_list = llm_configs.get(role) or []
        if config_list and config_list[0].get("base_url"):
            return config_list[0]["base_url"]
    return None

def Setup(
    repo_path: str,
    commit: str,
    language: str = "python",
    clone_dir: str = "data/repos",
    save_trajectories_path: Optional[str] = DEFAULT_TRAJECTORIES_PATH,
    db_path: Optional[str] = None,  
    index_path: Optional[str] = "data/indexes",
    llm_configs: Optional[dict] = None,
    image_name: Optional[str] = DEFAULT_IMAGE_NAME,
    admin_human_input_mode: str = "ALWAYS",
):
    if not os.path.exists(DEFAULT_PATCHES_DIR):
        os.makedirs(DEFAULT_PATCHES_DIR)
    
    # initialize the github repository
    gh_token = os.environ.get("GITHUB_TOKEN", None)
    is_local, repo_path = check_local_or_remote(repo_path)
    repo_dir = clone_repo(repo_path, commit, clone_dir, gh_token, logger) if not is_local else repo_path
    repo_dir = os.path.join(os.getcwd(), repo_dir)

    if save_trajectories_path and not os.path.exists(save_trajectories_path):
        os.makedirs(save_trajectories_path)
        
    # Set up the tool kernel
    jupyter_executor, docker_executor = initialize_tools(repo_dir, db_path, index_path, language, image_name)

    logger.info("Initialized tools")    
    # Set up the navigator, executor and generator agent (the system)
    summarizer = load_summarizer()
    system_nav = navigator_prompts.system_nav
    system_edit = editor_prompts.system_edit
    system_exec = executor_prompts.system_exec
    system_plan = planner_prompts.system_plan
    
    user_proxy = UserProxyAgent(
        name="Admin",
        system_message="A human admin. Interact with the planner to discuss the plan to resolve a codebase-related query.",
        human_input_mode=admin_human_input_mode,
        code_execution_config=False,
        default_auto_reply="",
        max_consecutive_auto_reply=0 if admin_human_input_mode == "ALWAYS" else 100,
    )
    
    navigator = load_agent_navigator(
        llm_configs["nav"],
        jupyter_executor,
        system_nav,
        summarizer
    )
    
    editor = load_agent_editor(
        llm_configs["edit"],
        jupyter_executor,
        system_edit,
        repo_dir
    )
    
    executor = load_agent_executor(
        llm_configs["exec"],
        docker_executor,
        system_exec,
        summarizer
    )
         
    planner = load_agent_planner(
        system_plan,
        llm_configs["plan"]
    )
    
    manager = load_manager(
        user_proxy=user_proxy,
        planner=planner,
        navigator=navigator,
        editor=editor,
        executor=executor,
        llm_config=llm_configs,
        repo_dir=repo_dir,
    )
        
    return manager, user_proxy, repo_dir, is_local

class HyperAgent:
    def __init__(
        self,
        repo_path,
        commit="str",
        language="python",
        clone_dir="data/repos",
        save_trajectories_path=DEFAULT_TRAJECTORIES_PATH,
        llm_configs = DEFAULT_LLM_CONFIGS,
        verbose = DEFAULT_VERBOSE_LEVEL,
        image_name = DEFAULT_IMAGE_NAME,
        admin_human_input_mode: str = "ALWAYS",
        instance_id: Optional[str] = None,
    ):
        self.repo_path = repo_path
        self.language = language
        self.save_trajectories_path = save_trajectories_path
        self.llm_configs = llm_configs
        self.instance_id = instance_id
        self._last_metrics_payload = None
        self._last_run_status = None
        self.commit = commit
        self.system, self.user_proxy, repo_dir, is_local_repo = Setup(
            self.repo_path,
            commit,
            language=language,
            clone_dir=clone_dir,
            save_trajectories_path=save_trajectories_path,
            llm_configs=llm_configs,
            image_name=image_name,
            admin_human_input_mode=admin_human_input_mode,
        )
        self.repo_dir = repo_dir
        self._is_local_repo = is_local_repo
        self._reset_commit = None if is_local_repo else commit
        self.verbose = verbose

    def _reset_repo_to_original_checkout(self):
        if self._is_local_repo or not self._reset_commit:
            return
        _reset_repo_checkout(Path(self.repo_dir), self._reset_commit)

    def _bind_run_session(self, session):
        bound_agents = []
        for agent in _iter_agent_tree(self.system):
            setattr(agent, "_hyperagent_run_session", session)
            bound_agents.append(agent)
        setattr(self.user_proxy, "_hyperagent_run_session", session)
        bound_agents.append(self.user_proxy)
        return bound_agents

    def _clear_run_session_bindings(self, bound_agents):
        for agent in bound_agents:
            if hasattr(agent, "_hyperagent_run_session"):
                delattr(agent, "_hyperagent_run_session")

    def _serialize_chat_result(self, result):
        if result is None:
            return None
        if hasattr(result, "chat_history"):
            return {
                "chat_id": getattr(result, "chat_id", None),
                "chat_history": getattr(result, "chat_history", None),
                "summary": getattr(result, "summary", None),
                "cost": getattr(result, "cost", None),
                "human_input": getattr(result, "human_input", None),
            }
        return result

    def _summarize_run_status(self):
        groupchat = getattr(self.system, "groupchat", None)
        groupchat_messages = _collect_groupchat_messages(self.system)
        groupchat_max_round = getattr(groupchat, "max_round", None)
        patch_text = extract_patch(self.repo_dir)
        patch_present = bool(patch_text.strip())
        changed_files = self._get_changed_files()
        last_message = groupchat_messages[-1] if groupchat_messages else {}
        last_content = (last_message.get("content") or "") if isinstance(last_message, dict) else ""

        planner_terminated = False
        if last_message:
            planner_terminated = _planner_can_terminate(
                last_message,
                self.llm_configs.get("type"),
                repo_dir=self.repo_dir,
            )

        if planner_terminated:
            termination_reason = "planner_final_answer_with_patch"
            completed = True
        elif not groupchat_messages:
            termination_reason = "no_messages"
            completed = False
        elif last_message.get("name") == "Planner" and "Final Answer" in last_content:
            termination_reason = "planner_final_answer_without_patch"
            completed = False
        elif groupchat_max_round is not None and len(groupchat_messages) >= groupchat_max_round:
            termination_reason = "max_round"
            completed = False
        else:
            termination_reason = "stopped_without_termination"
            completed = False

        return {
            "completed": completed,
            "termination_reason": termination_reason,
            "patch_present": patch_present,
            "patch_length_chars": len(patch_text),
            "changed_files_count": len(changed_files),
            "groupchat_message_count": len(groupchat_messages),
            "groupchat_max_round": groupchat_max_round,
            "last_message_name": last_message.get("name") if isinstance(last_message, dict) else None,
        }

    def _get_changed_files(self):
        try:
            result = subprocess.run(
                ["git", "status", "--short"],
                cwd=self.repo_dir,
                capture_output=True,
                text=True,
                check=False,
            )
            lines = [line for line in result.stdout.splitlines() if line.strip()]
            changed_files = []
            for line in lines:
                status = line[:2]
                path = line[3:] if len(line) > 3 else ""
                changed_files.append({"status": status, "path": path})
            return changed_files
        except Exception:
            return []

    def _save_run_artifacts(self, query, result, run_id=None, metrics_payload=None):
        if not self.save_trajectories_path:
            return

        run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = Path(self.save_trajectories_path) / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        serialized_result = self._serialize_chat_result(result)
        changed_files = self._get_changed_files()
        groupchat_messages = _collect_groupchat_messages(self.system)
        inner_monologue_histories = _collect_inner_monologue_histories(self.system)
        run_status = self._last_run_status or self._summarize_run_status()

        metadata = {
            "run_id": run_id,
            "timestamp": datetime.now().isoformat(),
            "instance_id": self.instance_id,
            "repo_dir": self.repo_dir,
            "query": query,
            "changed_files": changed_files,
            "groupchat_message_count": len(groupchat_messages),
            "run_status": run_status,
            "inner_monologue_invocation_counts": {
                agent_name: len(history)
                for agent_name, history in inner_monologue_histories.items()
            },
            "result": serialized_result,
        }

        (run_dir / "query.txt").write_text(query + "\n", encoding="utf-8")
        (run_dir / "result.json").write_text(
            _json_dump(metadata),
            encoding="utf-8",
        )
        (run_dir / "summary.txt").write_text(
            (serialized_result or {}).get("summary", "") + "\n" if isinstance(serialized_result, dict) else "",
            encoding="utf-8",
        )
        (run_dir / "chat_history.json").write_text(
            _json_dump((serialized_result or {}).get("chat_history", [])),
            encoding="utf-8",
        )
        (run_dir / "groupchat_history.json").write_text(
            _json_dump(groupchat_messages),
            encoding="utf-8",
        )
        for agent_name, history in inner_monologue_histories.items():
            (run_dir / f"{agent_name}_inner_history.json").write_text(
                _json_dump(history),
                encoding="utf-8",
            )

        if metrics_payload is not None:
            (run_dir / "metrics.json").write_text(
                _json_dump(metrics_payload),
                encoding="utf-8",
            )

        try:
            patch_text = extract_patch(self.repo_dir)
            (run_dir / "diff.patch").write_text(patch_text, encoding="utf-8")
        except Exception:
            (run_dir / "diff.patch").write_text("", encoding="utf-8")

    def query_codebase(self, query, run_id=None):
        self._reset_repo_to_original_checkout()
        run_id = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
        session = RunMetricsSession(
            run_id=run_id,
            backend=get_backend_name_from_llm_configs(self.llm_configs),
            model=get_model_name_from_llm_configs(self.llm_configs),
            instance_id=self.instance_id,
            base_url=_get_primary_base_url(self.llm_configs),
        )
        token = set_current_run_session(session)
        bound_agents = self._bind_run_session(session)
        result = None
        try:
            session.start()
            result = self.user_proxy.initiate_chat(
                self.system, message=query, silent=self.verbose
            )
            self._last_run_status = self._summarize_run_status()
            return result
        finally:
            self._clear_run_session_bindings(bound_agents)
            try:
                session.finish()
                self._last_metrics_payload = session.to_payload()
            except Exception:
                self._last_metrics_payload = None
            self._last_run_status = self._summarize_run_status()
            if self._last_metrics_payload is not None:
                self._last_metrics_payload.setdefault("run", {}).update(self._last_run_status)
            reset_current_run_session(token)
            self._save_run_artifacts(
                query,
                result,
                run_id=run_id,
                metrics_payload=self._last_metrics_payload,
            )
