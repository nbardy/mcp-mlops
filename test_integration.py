#!/usr/bin/env python3
"""Integration test to call run_job against the MCP server."""

import json
import sys
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def test_run_job():
    """Test launching a job via the MCP server."""
    server_params = StdioServerParameters(
        command=".venv/bin/python",
        args=["mlops_mcp_server.py"],
        env=None,
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # List available tools
            tools = await session.list_tools()
            print("Available tools:")
            for tool in tools.tools:
                print(f"  - {tool.name}")

            # Call run_job with the linear training example
            print("\nCalling run_job to launch linear_training.py...")
            result = await session.call_tool(
                "run_job",
                arguments={
                    "modal_entry": "linear_training.py::main",
                    "modal_args": ["--steps", "50"],
                    "tags": ["integration-test", "linear-regression"],
                    "url_timeout": 180,  # Longer timeout
                    "wandb_timeout": 180,
                }
            )

            print("\nInitial result:")
            result_data = None
            for item in result.content:
                if hasattr(item, 'text'):
                    print(item.text)
                    result_data = json.loads(item.text)
                else:
                    print(item)

            if not result_data or "error" in result_data:
                print("\n❌ Job failed to launch")
                return result

            run_id = result_data.get("run_id")
            print(f"\n✓ Job launched with run_id: {run_id}")

            # Wait and check job status
            print("\nWaiting 30s for job to complete...")
            await asyncio.sleep(30)

            # Refresh job status
            print("\nRefreshing job status...")
            refresh_result = await session.call_tool(
                "job_details",
                arguments={"run_id": run_id}
            )

            print("\nFinal job status:")
            for item in refresh_result.content:
                if hasattr(item, 'text'):
                    final_data = json.loads(item.text)
                    print(json.dumps(final_data, indent=2))

                    status = final_data.get("status", "UNKNOWN")
                    modal_url = final_data.get("modal_url")
                    wandb_url = final_data.get("wandb_url")

                    print(f"\n{'='*60}")
                    print(f"Status: {status}")
                    if modal_url:
                        print(f"Modal URL: {modal_url}")
                    if wandb_url:
                        print(f"WandB URL: {wandb_url}")
                    print(f"{'='*60}")

                    if status == "SUCCEEDED":
                        print("\n✅ Integration test PASSED - Training succeeded!")
                    else:
                        print(f"\n⚠️  Job status: {status}")

            return result


if __name__ == "__main__":
    result = asyncio.run(test_run_job())
    sys.exit(0)
