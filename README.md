    
<p align="center">
    <br>
    <img src="assets/hyperagent-logo-zip-file/svg/logo-no-background.svg" width="600"/>
    <br>
<p>
<div align="center">
 


[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT) [![Python 3.10](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/release/python-380/) [![arXiv](https://img.shields.io/badge/📝-Paper-red)](paper/main.pdf)

    
# Generalist Software Engineering Agents to Solve Coding Tasks at Scale

<!-- 
[![Code License](https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg)](https://github.com/bdqnghi/CodeTF_personal/blob/main/LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/release/python-390/)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black) -->
 </div>   
    
## Overview

HyperAgent is a generalist multi-agent system designed to tackle a wide spectrum of software engineering (SE) tasks across various programming languages. Unlike existing LLM-based software agents that typically specialize in specific tasks, HyperAgent mimics human developers' workflows to address diverse SE challenges. Comprising four specialized agents (Planner, Navigator, Code Editor, and Executor), it manages the full lifecycle of SE tasks from conception to verification. 

HyperAgent demonstrates state-of-the-art performance in:

- GitHub issue resolution ([SWE-Bench-Python](https://www.swebench.com/)): 31.4% on Resolved Rate on SWE-Bench Verified and 25% on SWE-Bench Lite. The results has currently been verifing on swe-bench (https://github.com/swe-bench/experiments/pull/80)
- Repository-level code generation ([RepoExec-Python](https://github.com/FSoft-AI4Code/RepoExec)): 53.3% on Pass@5.
- Fault localization and program repair ([Defects4J-Java](https://github.com/rjust/defects4j)): 249 bugs fixed.

Notably, HyperAgent is designed to handle a codebase written in a wide range of programming languages. We currently support Python and Java and plan to expand to other languages on other tasks/benchmarks in the future. We believe we are the first software engineering agent designed to handle a variety of software engineering tasks across multiple programming languages.

### Key Features
- Generalizability: Easily adapts to various tasks with minimal configuration changes.
- Efficiency: Optimized agents manage processes of varying complexity using appropriate LLM capabilities.
- Scalability: Built to handle large-scale, real-world software engineering scenarios effectively.
- Multi-task Proficiency: Excels in GitHub issue resolution, code generation, fault localization, and program repair. existing development workflow with its Python API, allowing for flexible and powerful code interactions.

## Architecture
<p align="center">
    <br>
    <img src="assets/method_overview.png" width="950"/>
    <br>
<p>

## Runtime Caching and Evaluation Changes

This fork adds runtime caching and metrics instrumentation for local SWE-bench style
experiments. The goal is to reduce repeated LLM and tool work during multi-agent
repair runs and to make cached versus non-cached runs measurable.

### Cache Types

- Exact LLM request cache: reuses an identical sanitized LLM request for the same
  backend, model, subagent role, subgoal, and final-answer state.
- Stage reuse cache: reuses an LLM response when a subagent reaches an equivalent
  execution stage. HyperAgent records strict, normalized, and relaxed stage-reuse
  keys based on subagent role, normalized subgoal, tool/action signatures, and
  grounded observation anchors.
- Post-tool reply cache: reuses the LLM response immediately after an equivalent
  tool observation and local context.
- Tool cache: reuses read-only tool observations such as `open_file`,
  `open_file_gen`, `code_search`, `find_file`, and symbol/reference lookups.
- Normalized tool reuse: reuses equivalent read-only tool actions after normalizing
  tool names and action signatures.
- Executor exact repeat cache: optionally reuses exact repeated shell blocks from
  the executor. This skips repeated tool execution, but it does not directly skip
  vLLM requests.

Only LLM-side cache hits, such as exact request cache, stage reuse, and post-tool
reply cache, count as avoided vLLM requests. Tool cache hits reduce tool/runtime
latency and can indirectly make later LLM stage reuse more likely.

### Metrics Artifacts

Runs now emit richer telemetry in each run directory:

- `metrics.json`: wall time, LLM-only time, token counts, prefill/decode ratio,
  cache hit counts, tool-stage metrics, GPU active seconds, and vLLM provenance.
- `run_summary.json`: run status, timeout status, backend, model, and patch status.
- `result.json`, `diff.patch`, `summary.txt`, and per-agent history files for
  replay and debugging.

Useful cache-related metrics include:

- `cache.num_vllm_requests_executed`
- `cache.num_vllm_requests_avoided`
- `cache.num_stage_reuse_hits`
- `cache.num_relaxed_stage_reuse_hits`
- `cache.num_tool_cache_hits`
- `cache.num_executor_repeat_hits`

### Runtime Flags

Caching and local backend behavior are controlled with environment variables:

```bash
# Enable HyperAgent runtime caches.
export HYPERAGENT_STAGE_CACHE_ENABLED=true

# Optional: allow repeated executor shell blocks to reuse prior observations.
export HYPERAGENT_EXECUTOR_REPEAT_CACHE_ENABLED=true

# Local OpenAI-compatible backend, such as vLLM.
export HYPERAGENT_LLM_MODEL=meta-llama/Meta-Llama-3-8B-Instruct
export HYPERAGENT_LLM_BASE_URL=http://localhost:5200/v1
export HYPERAGENT_LLM_API_KEY=EMPTY

# Optional context controls for smaller local models.
export HYPERAGENT_LLM_MAX_CONTEXT=3072
export HYPERAGENT_LLM_RESERVED_OUTPUT_TOKENS=512
export HYPERAGENT_LLM_CONTEXT_SAFETY_MARGIN=64
```

`vllm.env` is intentionally ignored by git and can be used for local server
settings.

## Installation and Usage
HyperAgent has both Python dependencies and system-level search/runtime
dependencies. Use Python 3.10 and keep the environment name `hyperagent` unless
you also update the executor configuration, because the executor expects a
Jupyter kernel with that name.

### System Dependencies

HyperAgent uses Zoekt for code search. Install Go first, then install Zoekt:

```bash
go install github.com/sourcegraph/zoekt/cmd/zoekt-index@latest
go install github.com/sourcegraph/zoekt/cmd/zoekt-webserver@latest
```

Install universal-ctags for semantic code search. Follow the Sourcegraph
instructions [here](https://github.com/sourcegraph/sourcegraph/blob/main/doc/dev/how-to/zoekt_local_dev.md#install-ctags),
then set:

```bash
export CTAGS_COMMAND=universal-ctags
```

For SWE-bench evaluation, install Docker and make sure the current user can run
Docker commands. For local vLLM experiments, use a CUDA-capable machine with a
compatible NVIDIA driver. `pynvml` is used to sample GPU activity during runs.

### Python Environment

Create and activate a fresh Python 3.10 environment:

```bash
conda create -n hyperagent python=3.10
conda activate hyperagent
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m ipykernel install --user --name hyperagent --display-name hyperagent
```

The pinned `requirements.txt` includes the core agent stack, SWE-bench tooling,
Docker integration, OpenAI-compatible clients, vLLM support, test dependencies,
and telemetry dependencies such as `pynvml` and `python-dotenv`.

### Backend Configuration

Use one of the following backend modes:

```bash
# OpenAI-compatible hosted API.
export OPENAI_API_KEY=your_key_here
export OPENAI_MODEL=your_model_here

# Optional override for OpenAI-compatible hosted endpoints.
export OPENAI_BASE_URL=https://api.openai.com/v1
```

```bash
# Local vLLM OpenAI-compatible server.
export HYPERAGENT_LLM_MODEL=meta-llama/Meta-Llama-3-8B-Instruct
export HYPERAGENT_LLM_BASE_URL=http://localhost:5200/v1
export HYPERAGENT_LLM_API_KEY=EMPTY
```

To launch vLLM from an env file:

```bash
cp vllm.env.example vllm.env
python scripts/start_vllm.py --env-file vllm.env
```

Adjust `vllm.env` for your model and machine. The template includes optional
`VLLM_*` settings such as `VLLM_GPU_MEMORY_UTILIZATION`, `VLLM_MAX_MODEL_LEN`,
`VLLM_DTYPE`, and `VLLM_EXTRA_ARGS`.

### Quick Test
To test the hyperagent with general prompt, you can run the following command:
```bash
OPENAI_API_KEY=your_key_here OPENAI_MODEL=your_openai_model_here \
python3 main.py \
  --repo "$HOME/Desktop/your-repo" \
  --language "python" \
  --clone_dir "$HOME/Desktop" \
  --save_trajectories_path "$HOME/Desktop/hyperagent_runs" \
  --prompt "I want to create a FastAPI app to handle GET requests from the OpenAI API"
```

For a local vLLM OpenAI-compatible server, start the server first and then point HyperAgent at it:
```bash
HYPERAGENT_LLM_MODEL=meta-llama/Meta-Llama-3-8B-Instruct \
HYPERAGENT_LLM_BASE_URL=http://localhost:5200/v1 \
HYPERAGENT_LLM_API_KEY=EMPTY \
python3 main.py \
  --provider vllm \
  --repo "$HOME/Desktop/your-repo" \
  --language "python" \
  --clone_dir "$HOME/Desktop" \
  --save_trajectories_path "$HOME/Desktop/hyperagent_runs" \
  --prompt "I want to create a FastAPI app to handle GET requests from the OpenAI API"
```
### General usage
```python
from hyperagent import HyperAgent
pilot = HyperAgent(repo, commit=commit, language=language, clone_dir="data/repos")
```
with `repo` is the repository URL, `commit` is the commit hash, `language` is the programming language of the repository, and `clone_dir` is the directory to store the cloned repository. You also can configure the agents by setting the `config` parameter. 

Hyperagent supports 2 modes: patch and predict. In the patch mode, the agent will generate a patch for the given task. In the predict mode, the agent will predict the next token for the given task (for example, repoQA or fault location).

```python
config = {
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
```

HyperAgent is a software generalist agent, therefore it can be used to solve various software engineering tasks. We provide a few examples of how to use HyperAgent to solve different tasks in the `scripts` folder. This is easily configured via an input template prompt for each task.

For example, in `src/hyperagent/tasks/github_issue_resolution.py`, we provide a script to resolve GitHub issues using HyperAgent. The script will prompt the user to input the issue title and description, and then HyperAgent will generate a patch to resolve the issue. 
```python
def run(self, system, idx) -> Result:
      prompt = self.construct_prompt(idx)
      system.query_codebase(prompt)
      prediction_patch = extract_patch(system.repo_dir)
      return prediction_patch
```

If you want to use HyperAgent to solve other tasks and systematically evaluate the results, you can create a new task class and implement the `run` method. The `run` method should return the result of the task. 

## Reproduce Evaluation Results
To reproduce the results, please follow the instructions in the `scripts` folder. We provide the scripts to reproduce the results on SWE-Bench, RepoExec, and Defects4J datasets.

### SWE-Bench
```bash
python3 scripts/run_swe_bench.py --split "test"
```

To run SWE-bench with a local vLLM backend instead of OpenAI:
```bash
HYPERAGENT_LLM_MODEL=meta-llama/Meta-Llama-3-8B-Instruct \
HYPERAGENT_LLM_BASE_URL=http://localhost:5200/v1 \
HYPERAGENT_LLM_API_KEY=EMPTY \
python3 scripts/run_swe_bench.py \
  --provider vllm \
  --instance_id astropy__astropy-12907
```

If you prefer CLI overrides instead of environment variables:
```bash
python3 scripts/run_swe_bench.py \
  --provider vllm \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --base-url http://localhost:5200/v1 \
  --api-key EMPTY \
  --instance_id astropy__astropy-12907
```

### Fault Localization
```bash
python3 scripts/run_defects4j_fl.py
```

### Program Repair
```bash
python3 scripts/run_defects4j_apr.py
```

## Repository Hygiene Before Pushing

Before pushing this fork to a GitHub remote, review the working tree and avoid
committing local secrets or bulky experiment artifacts:

```bash
git status --short
git remote -v
```

Do not commit `.env`, API keys, local model caches, raw SWE-bench repositories,
or large generated result directories unless they are intentionally part of the
artifact. `vllm.env` is ignored; use `vllm.env.example` as the committed template.

If you are pushing to a new fork or private repository, add a separate remote
instead of overwriting the upstream `origin`:

```bash
git remote add fork git@github.com:<user-or-org>/<repo>.git
git push -u fork main
```

# Citing HyperAgent

If you're using HyperAgent in your research or applications, please cite using this BibTeX:
```bibtex
@article{huy2024hyperagent,
  title={HyperAgent: Generalist Software Engineering Agents to Solve Coding Tasks at Scale},
  author={Phan, Huy Nhat and Nguyen, Phong X and Bui, Nghi DQ},
  journal={arXiv preprint arXiv:2406.11912},
  year={2024}
}
```

# Contact us
If you have any questions, comments or suggestions, please do not hesitate to contact us.
- Website: [fpt-aicenter](https://www.fpt-aicenter.com/ai-residency/)
- Email: bdqnghi@gmail.com

# License
[MIT License](LICENSE)
