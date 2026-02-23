#!/usr/bin/env python3
"""Manual test of the complete MCP workflow."""

import json
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    """Test the complete workflow."""
    server_params = StdioServerParameters(
        command=".venv/bin/python",
        args=["mlops_mcp_server.py"],
        env=None,
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            print("=" * 60)
            print("STEP 1: Launch a job")
            print("=" * 60)

            result = await session.call_tool(
                "run_job",
                arguments={
                    "modal_entry": "linear_training.py::main",
                    "modal_args": ["--steps", "30"],
                    "tags": ["manual-test"],
                }
            )

            # Parse result
            result_data = json.loads(result.content[0].text)
            run_id = result_data["run_id"]

            print(f"\nRun ID: {run_id}")
            print(f"Status: {result_data['status']}")
            print(f"Message: {result_data['message']}")
            print(f"Modal URL: {result_data.get('modal_url', 'Not yet available')}")
            print(f"Log path: {result_data['log_path']}")

            print("\n" + "=" * 60)
            print("STEP 2: Wait for job to complete (30s)")
            print("=" * 60)
            await asyncio.sleep(30)

            print("\n" + "=" * 60)
            print("STEP 3: Get job details with URLs")
            print("=" * 60)

            details = await session.call_tool(
                "job_details",
                arguments={"run_id": run_id}
            )

            details_data = json.loads(details.content[0].text)

            print(f"\nRun ID: {details_data['run_id']}")
            print(f"Status: {details_data['status']}")
            print(f"Modal URL: {details_data.get('modal_url', 'None')}")
            print(f"WandB URL: {details_data.get('wandb_url', 'None')}")

            if details_data.get('modal_url'):
                print(f"\n✅ SUCCESS - Modal URL captured!")
            else:
                print(f"\n⚠️  Modal URL still not available")

            print("\n" + "=" * 60)
            print("STEP 4: View latest jobs")
            print("=" * 60)

            latest = await session.call_tool(
                "see_latest_jobs",
                arguments={"limit": 3}
            )

            latest_data = json.loads(latest.content[0].text)
            print(f"\nFound {len(latest_data['items'])} recent jobs")
            for job in latest_data['items'][:3]:
                print(f"  - {job['run_id'][:8]}... | {job['status']} | {job.get('modal_url', 'no URL')[:50]}...")


if __name__ == "__main__":
    asyncio.run(main())
