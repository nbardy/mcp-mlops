#!/usr/bin/env python3
"""
Lean MLOps Jobs MCP Server (Modal-first)

Implements the minimal MCP endpoints and utilities:
- launch_job (alias run_job)
- see_latest_jobs (last N)
- job_details
- refresh_job
- refresh_jobs
- list_all_jobs
- search_logs
- request_report (TODO stub, writes to queue)
- view_report (TODO stub)

Design goals:
- Block only for early health (Modal URL + optional W&B URL), then detach.
- Keep responses compact (no streaming log walls).
- Persist a tiny metadata tree per run plus a global index for fast listing.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from fastmcp import FastMCP

BASE_DIR = Path(os.environ.get("MCP_MLOPS_BASE_DIR", "~/.mcp_mlops")).expanduser()
RUNS_DIR = BASE_DIR / "runs"
INDEX_PATH = BASE_DIR / "runs_index.jsonl"
REPORTS_DIR = BASE_DIR / "reports"
REPORT_QUEUE = REPORTS_DIR / "queue.jsonl"

MODAL_URL_REGEX = re.compile(
    os.environ.get(
        "MCP_MLOPS_MODAL_URL_REGEX",
        r"https?://modal\.com/apps/[^\s]+",
    )
)
WANDB_URL_REGEX = re.compile(
    os.environ.get(
        "MCP_MLOPS_WANDB_URL_REGEX",
        r"https?://wandb\.ai/[^\s]+",
    )
)
ERROR_REGEXES = [
    re.compile(r"Traceback"),
    re.compile(r"\bERROR\b"),
    re.compile(r"\bFAILED\b"),
]

DEFAULT_CONTEXT_LINES = int(os.environ.get("MCP_MLOPS_SEARCH_CONTEXT", "2"))
DEFAULT_RECENT_KB = int(os.environ.get("MCP_MLOPS_SEARCH_RECENT_KB", "256"))

S_QUEUED = "QUEUED"
S_LOADING = "LOADING"
S_RUNNING = "RUNNING"
S_FAILED = "FAILED"
S_SUCCEEDED = "SUCCEEDED"
S_STALLED = "STALLED"
S_UNKNOWN = "UNKNOWN"


@dataclass
class RunSummary:
    run_id: str
    input_id: str
    created_at: str
    updated_at: str
    status: str
    movie_id: Optional[str] = None
    tags: Optional[List[str]] = None
    pid: Optional[int] = None
    log_path: Optional[str] = None
    modal_url: Optional[str] = None
    modal_children: Optional[List[str]] = None
    wandb_url: Optional[str] = None
    modal_state: Optional[str] = None
    wandb_state: Optional[str] = None
    last_error_snippet: Optional[str] = None
    command: Optional[List[str]] = None
    workdir: Optional[str] = None
    env_keys: Optional[List[str]] = None
    inputs_path: Optional[str] = None
    meta_dir: Optional[str] = None


def _now_iso() -> str:
    return dt.datetime.utcnow().replace(tzinfo=dt.timezone.utc).isoformat()


def _ensure_dirs() -> None:
    for path in (BASE_DIR, RUNS_DIR, REPORTS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def _run_dir(movie_id: Optional[str], run_id: str) -> Path:
    if movie_id:
        return RUNS_DIR / movie_id / run_id
    return RUNS_DIR / run_id


def _paths_for(run_dir: Path) -> Dict[str, Path]:
    return {
        "inputs": run_dir / "inputs",
        "metadata": run_dir / "metadata",
        "logs": run_dir / "logs",
        "inputs_config": run_dir / "inputs" / "config.json",
        "summary": run_dir / "metadata" / "summary.json",
        "children": run_dir / "logs" / "modal_children.json",
        "modal_log": run_dir / "logs" / "modal.log",
        "wandb_log": run_dir / "logs" / "wandb.log",
    }


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _read_json(path: Path, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def _append_index(entry: Dict[str, Any]) -> None:
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _tail_index(n: int) -> List[Dict[str, Any]]:
    if not INDEX_PATH.exists():
        return []
    with open(INDEX_PATH, "r", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return rows[-n:]


def _normalize_payload(
    modal_entry: str,
    modal_args: Optional[List[str]],
    movie_id: Optional[str],
    tags: Optional[List[str]],
    env_vars: Optional[Dict[str, str]],
    workdir: Optional[str],
) -> Dict[str, Any]:
    return {
        "modal_entry": modal_entry,
        "modal_args": modal_args or [],
        "movie_id": movie_id,
        "tags": tags or [],
        "env_keys": sorted(list((env_vars or {}).keys())),
        "workdir": workdir or None,
    }


def _compute_input_id(payload: Dict[str, Any]) -> str:
    data = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:12]


def _spawn_detached_and_tee(
    cmd: List[str],
    env: Dict[str, str],
    cwd: Optional[str],
    log_path: Path,
) -> subprocess.Popen[Any]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_handle = open(log_path, "a", buffering=1, encoding="utf-8", errors="replace")

    creationflags = 0
    preexec_fn = None
    if platform.system() == "Windows":
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(
            subprocess, "DETACHED_PROCESS", 0
        )
    else:
        preexec_fn = os.setsid

    return subprocess.Popen(
        cmd,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        env=env,
        cwd=cwd,
        text=True,
        bufsize=1,
        creationflags=creationflags,
        preexec_fn=preexec_fn,
    )


def _file_exists(path: Path, timeout: float) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        if path.exists():
            return True
        time.sleep(0.1)
    return path.exists()


def tail_until(
    log_path: Path,
    regex: re.Pattern[str],
    timeout: float,
    start_offset: int = 0,
) -> Tuple[Optional[str], List[str]]:
    if not _file_exists(log_path, timeout=min(5.0, timeout)):
        return None, []

    # Wait for file to have content (Modal may create file before writing)
    t_start = time.time()
    while time.time() - t_start < min(10.0, timeout):
        try:
            if log_path.stat().st_size > 0:
                break
        except FileNotFoundError:
            pass
        time.sleep(0.1)

    position = start_offset
    ring: List[str] = []
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
                handle.seek(position)
                chunk = handle.read()
                if chunk:
                    position = handle.tell()
                    for line in chunk.splitlines():
                        match = regex.search(line)
                        if match:
                            return match.group(0), []
                        ring.append(line if len(line) <= 200 else line[:200] + "...")
                        if len(ring) > 20:
                            ring = ring[-20:]
        except (FileNotFoundError, IOError):
            pass
        time.sleep(0.2)
    return None, ring


def _extract_all(pattern: re.Pattern[str], text: str) -> List[str]:
    return sorted({match.group(0) for match in pattern.finditer(text)})


def check_for_children(log_path: Path) -> List[str]:
    if not log_path.exists():
        return []
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        return _extract_all(MODAL_URL_REGEX, text)
    except Exception:
        return []


def _process_exists(pid: Optional[int]) -> Optional[bool]:
    if pid is None:
        return None
    try:
        if platform.system() != "Windows":
            os.kill(pid, 0)
            return True
        return None
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _read_recent_kb(path: Path, kb: int) -> str:
    if not path.exists():
        return ""
    size = path.stat().st_size
    start = max(0, size - kb * 1024)
    with open(path, "r", encoding="utf-8", errors="replace") as handle:
        handle.seek(start)
        return handle.read()


def _error_snippet(log_path: Path) -> Optional[str]:
    text = _read_recent_kb(log_path, 256)
    for regex in ERROR_REGEXES:
        match = regex.search(text)
        if match:
            lines = text.splitlines()
            index = 0
            for i, line in enumerate(lines):
                if regex.search(line):
                    index = i
                    break
            snippet = "\n".join(lines[max(0, index - 1) : min(len(lines), index + 3)])
            return snippet[:600]
    return None


def _resolve_status(summary: RunSummary) -> str:
    proc = _process_exists(summary.pid)
    has_modal = bool(summary.modal_url)
    if proc is True:
        return S_RUNNING if has_modal else S_LOADING
    if proc is None:
        if summary.last_error_snippet:
            return S_FAILED
        return S_RUNNING if has_modal else S_LOADING
    if summary.last_error_snippet:
        return S_FAILED
    return S_SUCCEEDED


RUN_ID_RX = re.compile(r"/runs/([A-Za-z0-9\-_]+)")


def _modal_run_id_from_url(url: Optional[str]) -> Optional[str]:
    if not url:
        return None
    match = RUN_ID_RX.search(url)
    return match.group(1) if match else None


def _probe_modal_status(url: Optional[str]) -> Optional[str]:
    run_id = _modal_run_id_from_url(url)
    if not run_id:
        return None
    if not shutil.which("modal"):
        return None
    try:
        result = subprocess.run(
            ["modal", "runs", "get", run_id, "--json"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if result.returncode == 0 and result.stdout.strip():
            data = json.loads(result.stdout)
            state = data.get("status") or data.get("state")
            return str(state) if state else None
    except Exception:
        pass
    return None


def _read_summary(summary_path: Path) -> Optional[RunSummary]:
    data = _read_json(summary_path)
    if not data:
        return None
    return RunSummary(**data)


def _write_summary(summary_path: Path, summary: RunSummary) -> Dict[str, Any]:
    payload = asdict(summary)
    payload["updated_at"] = _now_iso()
    _atomic_write_json(summary_path, payload)
    return payload


def update_run_id_info(run_id: str) -> Dict[str, Any]:
    rows = _tail_index(10000)
    row = next((item for item in reversed(rows) if item.get("run_id") == run_id), None)
    if not row:
        raise ValueError(f"run_id not found in index: {run_id}")

    run_dir = Path(row["run_dir"])
    paths = _paths_for(run_dir)
    summary = _read_summary(paths["summary"])
    if not summary:
        raise ValueError(f"Missing summary for run_id {run_id} at {paths['summary']}")

    children = check_for_children(paths["modal_log"])
    if children:
        summary.modal_children = sorted(set(children))

    if not summary.modal_url:
        text = _read_recent_kb(paths["modal_log"], 256)
        urls = _extract_all(MODAL_URL_REGEX, text)
        if urls:
            summary.modal_url = urls[0]

    if not summary.wandb_url:
        text = _read_recent_kb(paths["modal_log"], 256)
        urls = _extract_all(WANDB_URL_REGEX, text)
        if urls:
            summary.wandb_url = urls[0]

    summary.last_error_snippet = _error_snippet(paths["modal_log"])
    summary.modal_state = _probe_modal_status(summary.modal_url)
    summary.status = _resolve_status(summary)

    payload = _write_summary(paths["summary"], summary)
    return payload


def _preflight() -> None:
    _ensure_dirs()
    if not shutil.which("modal"):
        raise RuntimeError(
            "Modal CLI not found. Install with `pip install modal` and login `modal token set ...`."
        )


def _build_command(modal_entry: str, modal_args: Optional[List[str]]) -> List[str]:
    cmd = ["modal", "run", modal_entry]
    if modal_args:
        cmd.extend(modal_args)
    return cmd


def launch_impl(
    modal_entry: str,
    modal_args: Optional[List[str]],
    movie_id: Optional[str],
    tags: Optional[List[str]],
    env_vars: Optional[Dict[str, str]],
    workdir: Optional[str],
    url_timeout: int,
    wandb_timeout: int,
) -> Dict[str, Any]:
    _preflight()

    normalized = _normalize_payload(modal_entry, modal_args, movie_id, tags, env_vars, workdir)
    input_id = _compute_input_id(normalized)
    run_id = str(uuid.uuid4())

    run_dir = _run_dir(movie_id, run_id)
    paths = _paths_for(run_dir)
    for key in ("inputs", "metadata", "logs"):
        paths[key].mkdir(parents=True, exist_ok=True)

    _atomic_write_json(paths["inputs_config"], normalized)

    cmd = _build_command(modal_entry, modal_args)
    env = os.environ.copy()
    if env_vars:
        env.update(env_vars)

    proc = _spawn_detached_and_tee(cmd, env, workdir, paths["modal_log"])

    # Wait for Modal to write initial output (up to 10s)
    waited = 0.0
    while waited < 10.0:
        if paths["modal_log"].exists() and paths["modal_log"].stat().st_size > 100:
            # Give an extra moment for buffering to flush
            time.sleep(1.0)
            break
        time.sleep(0.5)
        waited += 0.5

    summary = RunSummary(
        run_id=run_id,
        input_id=input_id,
        created_at=_now_iso(),
        updated_at=_now_iso(),
        status=S_QUEUED,
        movie_id=movie_id,
        tags=tags or [],
        pid=proc.pid,
        log_path=str(paths["modal_log"]),
        modal_url=None,
        modal_children=[],
        wandb_url=None,
        modal_state=None,
        wandb_state=None,
        last_error_snippet=None,
        command=cmd,
        workdir=workdir,
        env_keys=sorted(list((env_vars or {}).keys())),
        inputs_path=str(paths["inputs_config"]),
        meta_dir=str(paths["metadata"]),
    )
    _write_summary(paths["summary"], summary)

    _append_index(
        {
            "run_id": run_id,
            "input_id": input_id,
            "movie_id": movie_id,
            "tags": tags or [],
            "created_at": summary.created_at,
            "status": summary.status,
            "modal_entry": modal_entry,
            "run_dir": str(run_dir),
            "log_path": str(paths["modal_log"]),
        }
    )

    # Try reading URLs directly from the log file
    # (tail_until has timing issues with buffering during active writes)
    match_modal = None
    message_parts = [f"Launched job, waiting up to {waited:.1f}s for Modal output..."]

    try:
        text = _read_recent_kb(paths["modal_log"], 256)
        urls = _extract_all(MODAL_URL_REGEX, text)
        if urls:
            match_modal = urls[0]
            summary.modal_url = match_modal
            message_parts.append(f"Found Modal URL in stdout")

        wandb_urls = _extract_all(WANDB_URL_REGEX, text)
        if wandb_urls:
            summary.wandb_url = wandb_urls[0]
            message_parts.append(f"Found WandB URL in stdout")

        if not match_modal:
            summary.last_error_snippet = _error_snippet(paths["modal_log"])
            message_parts.append("URLs not yet available - use job_details or refresh_job to fetch later")
    except Exception as e:
        summary.last_error_snippet = f"Error extracting URLs: {str(e)}"
        message_parts.append(f"Error: {str(e)}")

    summary.modal_children = check_for_children(paths["modal_log"])
    summary.modal_state = _probe_modal_status(summary.modal_url)
    summary.status = _resolve_status(summary)

    payload = _write_summary(paths["summary"], summary)

    return {
        "run_id": run_id,
        "input_id": input_id,
        "status": payload["status"],
        "modal_url": payload.get("modal_url"),
        "wandb_url": payload.get("wandb_url"),
        "log_path": payload.get("log_path"),
        "message": " | ".join(message_parts),
        "last_error_snippet": payload.get("last_error_snippet"),
    }


def _search_one_log(
    path: Path,
    patterns: List[re.Pattern[str]],
    context: int,
    recent_kb: int,
) -> List[Dict[str, Any]]:
    text = _read_recent_kb(path, recent_kb)
    if not text:
        return []
    lines = text.splitlines()
    matches: List[Dict[str, Any]] = []
    for idx, line in enumerate(lines):
        for regex in patterns:
            if regex.search(line):
                start = max(0, idx - context)
                end = min(len(lines), idx + context + 1)
                snippet = "\n".join(lines[start:end])
                matches.append(
                    {
                        "line": idx,
                        "pattern": regex.pattern,
                        "snippet": snippet[:800],
                    }
                )
                break
    return matches


mcp = FastMCP("mlops-mcp-server")


@mcp.tool(description="Launch a Modal job and capture Modal and optional W&B URLs before detaching.")
async def launch_job(
    modal_entry: str,
    modal_args: Optional[List[str]] = None,
    movie_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
    env_vars: Optional[Dict[str, str]] = None,
    workdir: Optional[str] = None,
    url_timeout: int = 60,
    wandb_timeout: int = 60,
) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(
            launch_impl,
            modal_entry,
            modal_args,
            movie_id,
            tags,
            env_vars,
            workdir,
            url_timeout,
            wandb_timeout,
        )
    except Exception as exc:
        return {
            "error": str(exc),
            "hint": "Ensure Modal CLI is installed and logged in. Check modal_entry path 'module.py::func'.",
        }


async def run_job_impl(
    modal_entry: str,
    modal_args: Optional[List[str]] = None,
    movie_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
    env_vars: Optional[Dict[str, str]] = None,
    workdir: Optional[str] = None,
    url_timeout: int = 60,
    wandb_timeout: int = 60,
) -> Dict[str, Any]:
    try:
        return await asyncio.to_thread(
            launch_impl,
            modal_entry,
            modal_args,
            movie_id,
            tags,
            env_vars,
            workdir,
            url_timeout,
            wandb_timeout,
        )
    except Exception as exc:
        return {
            "error": str(exc),
            "hint": "Ensure Modal CLI is installed and logged in. Check modal_entry path 'module.py::func'.",
        }


@mcp.tool(description="Alias for launch_job.")
async def run_job(
    modal_entry: str,
    modal_args: Optional[List[str]] = None,
    movie_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
    env_vars: Optional[Dict[str, str]] = None,
    workdir: Optional[str] = None,
    url_timeout: int = 60,
    wandb_timeout: int = 60,
) -> Dict[str, Any]:
    return await run_job_impl(modal_entry, modal_args, movie_id, tags, env_vars, workdir, url_timeout, wandb_timeout)


@mcp.tool(description="Show the latest N jobs from the local index. Set refresh=true to update statuses.")
async def see_latest_jobs(limit: int = 200, refresh: bool = False) -> Dict[str, Any]:
    rows = await asyncio.to_thread(_tail_index, limit)
    if refresh:
        ids = [row["run_id"] for row in rows[-50:]]
        for rid in ids:
            with contextlib.suppress(Exception):
                await asyncio.to_thread(update_run_id_info, rid)
        rows = await asyncio.to_thread(_tail_index, limit)
    view: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        view[row["run_id"]] = row
    latest: List[Dict[str, Any]] = []
    for rid, row in list(view.items())[-limit:]:
        try:
            summary = _read_json(Path(row["run_dir"]) / "metadata" / "summary.json")
            if summary:
                row["status"] = summary.get("status", row.get("status"))
                row["modal_url"] = summary.get("modal_url")
                row["wandb_url"] = summary.get("wandb_url")
        except Exception:
            pass
        latest.append(row)
    return {"items": latest[-limit:]}


@mcp.tool(description="Return aggregated details for a run after refreshing state.")
async def job_details(run_id: str) -> Dict[str, Any]:
    try:
        payload = await asyncio.to_thread(update_run_id_info, run_id)
        return payload
    except Exception as exc:
        return {"error": str(exc)}


@mcp.tool(description="Refresh a single run by re-reading logs and probing Modal.")
async def refresh_job(run_id: str) -> Dict[str, Any]:
    try:
        payload = await asyncio.to_thread(update_run_id_info, run_id)
        return {"run_id": run_id, "updated": True, "summary": payload}
    except Exception as exc:
        return {"run_id": run_id, "updated": False, "error": str(exc)}


@mcp.tool(description="Refresh top K running jobs.")
async def refresh_jobs(max_to_refresh: int = 100) -> Dict[str, Any]:
    rows = await asyncio.to_thread(_tail_index, 10000)
    candidates: List[str] = []
    for row in reversed(rows):
        run_id = row["run_id"]
        summary = _read_json(Path(row["run_dir"]) / "metadata" / "summary.json")
        if summary and summary.get("status") in (S_RUNNING, S_LOADING) and run_id not in candidates:
            candidates.append(run_id)
        if len(candidates) >= max_to_refresh:
            break
    results = []
    for run_id in candidates:
        try:
            payload = await asyncio.to_thread(update_run_id_info, run_id)
            results.append({"run_id": run_id, "ok": True, "status": payload.get("status")})
        except Exception as exc:
            results.append({"run_id": run_id, "ok": False, "error": str(exc)})
    return {"refreshed": results}


@mcp.tool(description="Print concise table of recent jobs with status and URLs.")
async def list_all_jobs(limit: int = 100) -> Dict[str, Any]:
    rows = await see_latest_jobs(limit=limit, refresh=False)
    items = rows.get("items", [])
    table = []
    for row in items:
        summary = _read_json(Path(row["run_dir"]) / "metadata" / "summary.json")
        if summary:
            table.append(
                {
                    "run_id": row["run_id"],
                    "status": summary.get("status"),
                    "modal_url": summary.get("modal_url"),
                    "wandb_url": summary.get("wandb_url"),
                    "created_at": summary.get("created_at"),
                    "updated_at": summary.get("updated_at"),
                    "movie_id": row.get("movie_id"),
                    "tags": row.get("tags"),
                }
            )
    return {"rows": table[-limit:]}


@mcp.tool(description="Regex search across logs with small context windows.")
async def search_logs(
    patterns: List[str],
    run_ids: Optional[List[str]] = None,
    log_type: str = "modal",
    context: int = DEFAULT_CONTEXT_LINES,
    recent_kb: int = DEFAULT_RECENT_KB,
) -> Dict[str, Any]:
    rows = await asyncio.to_thread(_tail_index, 10000)
    compiled = [re.compile(pattern) for pattern in patterns]
    candidates: List[Tuple[str, Path]] = []
    if run_ids:
        idset = set(run_ids)
        for row in rows:
            if row["run_id"] in idset:
                candidates.append((row["run_id"], Path(row["run_dir"]) / "logs" / f"{log_type}.log"))
    else:
        for row in rows[-200:]:
            candidates.append((row["run_id"], Path(row["run_dir"]) / "logs" / f"{log_type}.log"))

    output: Dict[str, Any] = {"matches": []}
    for run_id, path in candidates:
        try:
            matches = await asyncio.to_thread(_search_one_log, path, compiled, context, recent_kb)
            if matches:
                output["matches"].append(
                    {
                        "run_id": run_id,
                        "log": str(path),
                        "results": matches[:10],
                    }
                )
        except Exception:
            continue
    return output


@mcp.tool(description="Queue a report request. Worker wiring is left as a TODO.")
async def request_report(
    run_id: str,
    report_payload: Dict[str, Any],
    submit_immediately: bool = False,
) -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    payload_hash = hashlib.sha256(json.dumps(report_payload, sort_keys=True).encode()).hexdigest()[:12]
    record = {
        "request_id": str(uuid.uuid4()),
        "run_id": run_id,
        "payload_hash": payload_hash,
        "submit": submit_immediately,
        "status": "pending",
        "created_at": _now_iso(),
        "payload": report_payload,
        "TODO": "Implement worker to submit to W&B and update status/urls",
    }
    with open(REPORT_QUEUE, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return {"queued": True, "request_id": record["request_id"], "payload_hash": payload_hash}


@mcp.tool(description="Lookup a report. Implementation pending.")
async def view_report(report_id: str) -> Dict[str, Any]:
    return {"report_id": report_id, "url": None, "TODO": "wire lookup; use webbrowser.open when URL is present"}


def cli() -> None:
    """Run the MCP server using stdio transport.

    IMPORTANT: This uses the correct FastMCP pattern where mcp.run() is called
    with a transport name ("stdio"), not with stream objects.
    FastMCP handles the stdio transport layer automatically.
    """
    _ensure_dirs()
    mcp.run(transport="stdio")


if __name__ == "__main__":
    cli()
