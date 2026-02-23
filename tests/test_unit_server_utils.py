import importlib
import json
import os
from pathlib import Path

import pytest


@pytest.fixture()
def server(tmp_path, monkeypatch):
    # Isolate state under a temporary base dir and reload module
    monkeypatch.setenv("MCP_MLOPS_BASE_DIR", str(tmp_path / "state"))
    import mlops_mcp_server as mod
    mod = importlib.reload(mod)
    return mod


def test_normalize_and_input_id_stability(server):
    a = server._normalize_payload(
        modal_entry="x.py::main",
        modal_args=["--a", "1"],
        movie_id="m1",
        tags=["t1", "t2"],
        env_vars={"B": "2", "A": "1"},
        workdir="/tmp",
    )
    b = server._normalize_payload(
        modal_entry="x.py::main",
        modal_args=["--a", "1"],
        movie_id="m1",
        tags=["t1", "t2"],
        env_vars={"A": "1", "B": "2"},
        workdir="/tmp",
    )
    assert a == b
    assert server._compute_input_id(a) == server._compute_input_id(b)


def test_run_dir_and_paths(server, tmp_path):
    run_dir = server._run_dir("movie", "rid")
    assert run_dir.as_posix().endswith("runs/movie/rid")
    p = server._paths_for(run_dir)
    assert set(["inputs", "metadata", "logs", "inputs_config", "summary", "children", "modal_log", "wandb_log"]) <= set(p.keys())


def test_append_and_tail_index(server, tmp_path):
    # Ensure base dir exists
    server._ensure_dirs()
    server._append_index({"run_id": "r1", "run_dir": "/x/r1"})
    server._append_index({"run_id": "r2", "run_dir": "/x/r2"})
    tail = server._tail_index(1)
    assert len(tail) == 1 and tail[0]["run_id"] == "r2"


def test_read_recent_and_error_snippet(server, tmp_path):
    log = tmp_path / "log.txt"
    lines = [
        "info start",
        "working",
        "Traceback: boom",
        "line after",
        "done",
    ]
    log.write_text("\n".join(lines))
    text = server._read_recent_kb(log, 1)
    assert "Traceback" in text
    snippet = server._error_snippet(log)
    assert snippet and "Traceback" in snippet


def test_search_one_log(server, tmp_path):
    log = tmp_path / "modal.log"
    content = "hello\nModal dashboard: https://modal.com/apps/foo/runs/ABC123\nbye\n"
    log.write_text(content)
    patterns = [server.MODAL_URL_REGEX]
    matches = server._search_one_log(log, patterns, context=1, recent_kb=64)
    assert matches and "modal.com" in matches[0]["snippet"]


@pytest.mark.asyncio
async def test_search_logs_tool_with_index(server, tmp_path):
    # Simulate one indexed run with a modal log
    run_dir = tmp_path / "runs" / "rid1"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "metadata").mkdir(parents=True)
    (run_dir / "logs" / "modal.log").write_text(
        "x\nsee https://modal.com/apps/a/runs/XYZ\ny\n"
    )
    server._append_index({"run_id": "rid1", "run_dir": str(run_dir)})
    out = await server.search_logs(patterns=[r"modal\\.com"], run_ids=["rid1"])
    assert out["matches"] and out["matches"][0]["run_id"] == "rid1"


def test_update_run_id_info_without_modal_cli(server, tmp_path, monkeypatch):
    # Create a fake run with logs and summary; patch modal probe to avoid CLI
    run_dir = tmp_path / "runs" / "rid2"
    (run_dir / "logs").mkdir(parents=True)
    (run_dir / "metadata").mkdir(parents=True)
    (run_dir / "logs" / "modal.log").write_text(
        "booting...\nModal dashboard: https://modal.com/apps/a/runs/RUN123\nWANDB: https://wandb.ai/user/proj/runs/1\n"
    )
    summary_path = run_dir / "metadata" / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "run_id": "rid2",
                "input_id": "iid",
                "created_at": "2020-01-01T00:00:00Z",
                "updated_at": "2020-01-01T00:00:00Z",
                "status": server.S_QUEUED,
                "movie_id": None,
                "tags": [],
                "pid": None,
                "log_path": str(run_dir / "logs" / "modal.log"),
                "modal_url": None,
                "modal_children": [],
                "wandb_url": None,
                "modal_state": None,
                "wandb_state": None,
                "last_error_snippet": None,
                "command": ["modal", "run", "x.py::main"],
                "workdir": None,
                "env_keys": [],
                "inputs_path": str(run_dir / "inputs" / "config.json"),
                "meta_dir": str(run_dir / "metadata"),
            }
        )
    )
    server._append_index({"run_id": "rid2", "run_dir": str(run_dir)})
    monkeypatch.setattr(server, "_probe_modal_status", lambda url: None)
    payload = server.update_run_id_info("rid2")
    assert payload["modal_url"] and payload["wandb_url"]
    assert payload["status"] in {server.S_LOADING, server.S_RUNNING, server.S_SUCCEEDED}


@pytest.mark.asyncio
async def test_request_report_queue(server, tmp_path):
    # Ensure queue file gets a line
    resp = await server.request_report(run_id="abc", report_payload={"type": "summary"})
    assert resp["queued"] is True
    queue = server.REPORT_QUEUE
    assert queue.exists()
    line = queue.read_text().strip().splitlines()[-1]
    rec = json.loads(line)
    assert rec["run_id"] == "abc" and rec["status"] == "pending"
