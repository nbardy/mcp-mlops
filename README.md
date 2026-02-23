# mlops_agents

**mlops_agents is a set of tools for MLOPS Agents** - enabling AI assistants to launch, monitor, and debug ML training jobs autonomously.

> **Quick Links**: [MCP Quickstart](MCP_QUICKSTART.md) · [Full MCP Docs](MCP_SERVERS.md) · [Agent Benchmarks](benchmark/README.md)

---

# MCP + Modal MLOps Server

## Two MCP Servers in This Project

1. **mlops-modal-jobs** - Modal job management with W&B tracking *(main focus of this README)*
2. **run-safe-tools** - Safe command execution with timeout/monitoring

Both servers are configured in `.mcp.json` and ready to use in Claude Code.

**One-liner install:**
```bash
uv venv && uv pip install torch wandb fastmcp modal pytest pytest-asyncio && modal token set <your-token>
```

## The Loop

```
You: "Check the latest jobs and see if any failed"

AI: [Thinking: calling see_latest_jobs...]

    Found 3 recent jobs:
    1. Run 9x8y7z - FAILED - "RuntimeError: CUDA out of memory"
    2. Run 5a4b3c - SUCCEEDED
    3. Run 2d1e0f - RUNNING

You: "Get the error details"

AI: [Thinking: calling job_details("9x8y7z")...]

    Job 9x8y7z failed after 45 seconds
    Error: RuntimeError: CUDA out of memory (batch_size=128)
    Logs show: Trying to allocate 8GB on GPU with only 4GB available

You: "Fix it and relaunch with batch_size=64"

AI: [Thinking: need to modify the code...]
    [Editing train_gpt.py: batch_size 128 → 64]
    [Thinking: now launch with new config...]
    [Calling run_job with updated parameters...]

    ✓ Fixed and relaunched!
    Run ID: k9j8h7
    Status: RUNNING
    Modal: https://modal.com/apps/yourapp/runs/k9j8h7

You: "Check it"

AI: [Thinking: calling job_details("k9j8h7")...]

    Job k9j8h7 still running...
    Status: RUNNING (1m 30s elapsed)
    Latest logs: "Epoch 5/10, loss=0.15"
    GPU memory: 3.2GB / 4GB ✓

You: "Let me know when it finishes"

AI: [After 2 minutes, checking job status...]

    ✅ Job k9j8h7 completed successfully!
    Duration: 3m 45s

    📊 Modal: https://modal.com/apps/yourapp/runs/k9j8h7
    📈 WandB: https://wandb.ai/yourteam/project/runs/abc123

    Final: loss=0.042, accuracy=96.2%
```

That's it. Check latest → get error → fix → relaunch → monitor → done.

**Or just:**

```
You: "Check for errors and fix"

AI: [Calling see_latest_jobs...]
    [Calling job_details on run 9x8y7z...]
    [Calling search_logs for "CUDA"...]
    [Editing train_gpt.py: batch_size 128→64...]
    [Calling run_job...]

    ✓ Fixed OOM (batch_size 128→64), relaunched as k9j8h7
    Modal: https://modal.com/apps/yourapp/runs/k9j8h7
```

One prompt → autonomous chain → fixed and running.

## Run the server
```bash
.venv/bin/python mlops_mcp_server.py
```

## What this does

I got tired of babysitting long training runs and losing track of experiments. This MCP server lets you launch ML training jobs on Modal's GPUs and walk away. Your AI assistant tracks everything—logs, URLs, errors—so you can debug and relaunch without context switching.

The workflow: launch a job, it runs in the background on Modal, you check back later through your assistant. If it failed, you see the error, fix it, relaunch. Repeat until it works. No more terminal windows, no more "what was that command again", no more digging through logs manually.

The key is the iteration loop:
1. Launch training
2. Get Modal + WandB URLs back immediately
3. Job runs independently (hours if needed)
4. Check status anytime through your assistant
5. Errors? Search logs, fix code, relaunch
6. Everything tracked locally in `~/.mcp_mlops`

## The toolset

Small, focused set of MCP tools:
- **`run_job` / `launch_job`**: Shell out to `modal run`, capture URLs, detach
- **`see_latest_jobs`**: Quick view of recent runs with status
- **`job_details`**: Full info for a specific run (status, URLs, errors)
- **`search_logs`**: Regex search through job logs
- **`refresh_job`**: Rescan logs and update status

Internally uses `tail_until()` to reliably extract URLs from async job output—waits for the log file to appear, polls until it finds matching patterns (Modal/WandB URLs), then returns. This is why you get tracking links back even though Modal is still spinning up containers.

Job metadata stored as lightweight JSONL index + per-run folders with logs and status. Fast to query, easy to inspect manually.

## Why this matters

Modal gives you GPUs on demand. WandB tracks your experiments. But launching and monitoring through CLI gets tedious fast. This bridges your AI assistant with both platforms so the iteration cycle is conversational instead of mechanical.

You're basically delegating the boring parts (launching jobs, checking status, parsing errors) to your assistant while keeping control of the interesting parts (what to try next, how to fix bugs).

## Tests
```bash
# CPU smoke test
python3 -m pytest tests/test_linear_training.py

# Full MCP flow (requires modal CLI + credentials)
python3 -m pytest tests/test_mcp_tools.py

# Direct Modal test
modal run linear_training.py::main --steps 50
```

## How it works

Exposes MCP tools that shell out to `modal run`. When you launch a job:
1. Spawns `modal run` as detached subprocess
2. Tails the log file waiting for URLs to appear
3. Extracts Modal + WandB links via regex
4. Writes summary to `~/.mcp_mlops/runs/{run_id}/`
5. Returns immediately with tracking info

Job runs independently on Modal's infrastructure. You can check back anytime with `job_details` or `see_latest_jobs`. Logs are streamed locally so you can search them without hitting external APIs.

Two platforms doing the heavy lifting:
- **Modal**: Serverless GPU compute, handles containers/scheduling/scaling
- **Weights & Biases**: Experiment tracking with metrics dashboards and visualizations

---

## Agent Benchmarks

We've built a benchmark suite for testing LLM agents on real ML research tasks. Agents must fork baseline scripts and improve them under specific constraints.

**5 Core Tasks**:
1. **GPT on TinyStories** - Language modeling
2. **Image Diffusion on Julia Sets** - Generative modeling
3. **Video AR on Game of Life** - Temporal prediction
4. **RL an LLM** - Reinforcement learning (3 datasets, TODO)
5. **2D Gaussian Splat** - Image reconstruction via splatting

**3 Improvement Categories** (per task):
- **Model Only**: Architecture changes, param count limited
- **Optimizer Only**: Optimizer/schedule changes vs Adam baseline
- **Fused CUDA Kernels**: Speed optimizations via custom CUDA

**2 Benchmark Dimensions**:
- Speed: Fastest to reach target metric
- Accuracy: Best metric in fixed time budget

See [benchmark/README.md](benchmark/README.md) for full details, baseline scripts, and submission guidelines.

Perfect for testing whether AI agents can navigate ML codebases, debug training runs, and make hypothesis-driven improvements.
