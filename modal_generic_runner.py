"""
Generic Modal runner that executes a local Python script with an optional config file.

Features:
- Mounts the current repository into the container at /workspace
- Optionally installs pip packages at runtime (avoids per-run image builds)
- Runs `python -u <script> [--config <path>] [extra args...]`

Usage via MCP launch_job:
  launch_job(
    "modal_generic_runner.py::main",
    modal_args=["--script", "train.py", "--config", "configs/train.yaml", "--pip", "torch", "--pip", "wandb"]
  )
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from typing import List, Optional


try:
    import modal

    stub = modal.Stub("mlops-mcp-generic-runner")
    base_image = modal.Image.debian_slim().pip_install("pip", "setuptools", "wheel")

    workspace_mount = modal.Mount.from_local_dir(".", remote_path="/workspace")

    @stub.function(image=base_image, timeout=3600, mounts=[workspace_mount])
    def run_script_remote(
        script: str,
        config: Optional[str] = None,
        args: Optional[List[str]] = None,
        pip: Optional[List[str]] = None,
        workdir: str = "/workspace",
        env: Optional[dict] = None,
    ) -> int:
        # Install extra packages at runtime if requested
        if pip:
            subprocess.check_call([sys.executable, "-m", "pip", "install", *pip])

        os.chdir(workdir)
        cmd: List[str] = [sys.executable, "-u", script]
        if config:
            cmd.extend(["--config", config])
        if args:
            cmd.extend(args)

        proc_env = os.environ.copy()
        if env:
            proc_env.update({str(k): str(v) for k, v in env.items()})

        print("Running:", shlex.join(cmd))
        result = subprocess.run(cmd, env=proc_env)
        return int(result.returncode)

    @stub.local_entrypoint()
    def main(
        script: str,
        config: Optional[str] = None,
        args: Optional[List[str]] = None,
        pip: Optional[List[str]] = None,
        workdir: str = "/workspace",
    ) -> None:
        code = run_script_remote.remote(
            script=script,
            config=config,
            args=args or [],
            pip=pip or [],
            workdir=workdir,
        )
        print({"returncode": code})
except Exception:
    # Modal not installed; importing this file should not break local tooling.
    pass

