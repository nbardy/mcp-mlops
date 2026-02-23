#!/usr/bin/env python3
"""Quick test script to call the MCP launch_job function directly."""

import asyncio
import sys

# Add current directory to path
sys.path.insert(0, '.')

from mlops_mcp_server import launch_job


async def main():
    print("Launching linear training job via MCP...")

    result = await launch_job(
        modal_entry="linear_training.py::main",
        modal_args=["--steps", "50", "--lr", "0.1"],
        tags=["test", "linear-regression"],
        url_timeout=120,
        wandb_timeout=30,
    )

    print("\n=== Launch Result ===")
    print(f"Run ID: {result.get('run_id')}")
    print(f"Status: {result.get('status')}")
    print(f"Modal URL: {result.get('modal_url')}")
    print(f"WandB URL: {result.get('wandb_url')}")
    print(f"Log Path: {result.get('log_path')}")
    print(f"Message: {result.get('message')}")

    if result.get('last_error_snippet'):
        print(f"\nError Snippet:\n{result['last_error_snippet']}")


if __name__ == "__main__":
    asyncio.run(main())