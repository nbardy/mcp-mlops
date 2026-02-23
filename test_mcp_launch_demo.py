#!/usr/bin/env python3
"""
Demo script to launch a job using MCP server functions directly
"""
import sys
import os
import time

# Add current dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import just the launch_impl function and related utils
from mlops_mcp_server import launch_impl, update_run_id_info, _tail_index

def main():
    print("=" * 60)
    print("DEMO: Using MCP Server to Launch & Track Modal Jobs")
    print("=" * 60)

    # 1. Launch a job using the MCP server
    print("\n📦 Step 1: Launching job via MCP server...")
    print("   Entry point: linear_training.py::main")
    print("   Args: --steps 200 --lr 0.1\n")

    result = launch_impl(
        modal_entry="linear_training.py::main",
        modal_args=["--steps", "200", "--lr", "0.1"],
        movie_id="demo-project",
        tags=["demo", "linear-regression", "mcp-test"],
        env_vars=None,
        workdir=os.getcwd(),
        url_timeout=60,
        wandb_timeout=60,
    )

    print("✅ Job launched!")
    print(f"   Run ID: {result['run_id']}")
    print(f"   Status: {result['status']}")
    print(f"   Modal URL: {result.get('modal_url', 'Not yet available')}")
    print(f"   Log path: {result['log_path']}")
    print(f"   Message: {result['message']}\n")

    run_id = result['run_id']

    # 2. Wait for job to progress
    print("⏳ Step 2: Waiting 40 seconds for job to execute...")
    time.sleep(40)

    # 3. Check job details
    print("\n🔍 Step 3: Fetching updated job details...")
    try:
        details = update_run_id_info(run_id)
        print(f"   Status: {details.get('status')}")
        print(f"   Modal URL: {details.get('modal_url', 'N/A')}")
        print(f"   W&B URL: {details.get('wandb_url', 'N/A')}")
        print(f"   Modal State: {details.get('modal_state', 'N/A')}")
        if details.get('last_error_snippet'):
            print(f"\n   ⚠️  Error snippet:")
            print(f"   {details['last_error_snippet'][:300]}")
    except Exception as e:
        print(f"   Error fetching details: {e}")

    # 4. List latest jobs from index
    print("\n📋 Step 4: Listing latest jobs from index...")
    jobs = _tail_index(5)

    print(f"\n   Found {len(jobs)} recent job(s):")
    for idx, job in enumerate(jobs, 1):
        print(f"   {idx}. Run ID: {job['run_id'][:8]}...")
        print(f"      Status: {job.get('status', 'UNKNOWN')}")
        print(f"      Created: {job.get('created_at', 'N/A')}")
        print(f"      Tags: {job.get('tags', [])}")
        print(f"      Movie ID: {job.get('movie_id', 'N/A')}")
        print()

    print("=" * 60)
    print(f"✅ Demo complete!")
    print(f"   Job data: ~/.mcp_mlops/runs/{run_id}")
    print(f"   Logs: {result['log_path']}")
    print("=" * 60)

if __name__ == "__main__":
    main()
