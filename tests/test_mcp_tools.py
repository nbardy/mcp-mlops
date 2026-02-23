import importlib
import os
import shutil

import pytest


@pytest.fixture()
def mcp_server(tmp_path, monkeypatch):
    # Use a temporary base directory so tests do not touch real user state.
    base = tmp_path / "state"
    monkeypatch.setenv("MCP_MLOPS_BASE_DIR", str(base))

    import mlops_mcp_server

    server = importlib.reload(mlops_mcp_server)

    if not shutil.which("modal"):
        pytest.skip("Modal CLI not available; install modal to run integration test")

    required_env = ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"]
    if not all(os.environ.get(var) for var in required_env):
        pytest.skip("Modal credentials not configured (set MODAL_TOKEN_ID/SECRET)")

    return server


@pytest.mark.asyncio
async def test_launch_and_refresh_flow(mcp_server):
    response = await mcp_server.launch_job(
        "linear_training.py::main",
        modal_args=["--steps", "10"],
        url_timeout=120,
        wandb_timeout=30,
    )
    run_id = response["run_id"]

    assert response["modal_url"].startswith("https://modal.com/apps")
    assert response["status"] in {mcp_server.S_RUNNING, mcp_server.S_LOADING, mcp_server.S_SUCCEEDED}

    details = await mcp_server.job_details(run_id)
    assert details["modal_url"].startswith("https://modal.com")
    assert details["status"] in {mcp_server.S_RUNNING, mcp_server.S_LOADING, mcp_server.S_SUCCEEDED}
    assert details["command"][0:2] == ["modal", "run"]

    latest = await mcp_server.see_latest_jobs(limit=10, refresh=False)
    assert any(item["run_id"] == run_id for item in latest["items"])

    search = await mcp_server.search_logs(patterns=["Modal dashboard"], run_ids=[run_id])
    assert search["matches"]


@pytest.mark.asyncio
async def test_request_report_stub(mcp_server):
    resp = await mcp_server.request_report(run_id="abc", report_payload={"type": "summary"})
    assert resp["queued"] is True
    assert "request_id" in resp
