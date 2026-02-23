"""Core run-safe tooling shared by MCP server and Python API."""

from __future__ import annotations

import json
import os
import re
import shlex
import time
import uuid
from pathlib import Path
from subprocess import DEVNULL, Popen
from typing import Any, Dict, Optional, Tuple, TypedDict

try:  # Optional import for type checking without runtime dependency.
    from mcp.server.fastmcp import Context
except Exception:  # pragma: no cover - fallback for environments without fastmcp
    Context = Any  # type: ignore

DEFAULT_BASE = Path.home() / ".llm_tools"
SNAPSHOT_LINES = 200
TAIL_READ_BYTES = 8192


class RunSafeData(TypedDict, total=False):
    uuid: str
    base_dir: str
    run_dir: str
    pid: Optional[int]
    exited_in_preview: bool
    returncode: Optional[int]
    seconds: float
    tail_lines: int
    log_paths: Dict[str, str]
    meta_path: str
    stdout_tail: str
    stderr_tail: str
    stdlog_tail: str
    recon_cmd: Optional[str]


class TailResult(TypedDict, total=False):
    uuid: str
    pid: Optional[int]
    state: str
    matched: bool
    until: Optional[str]
    stdout_bytes: int
    stderr_bytes: int
    stdlog_bytes: int
    log_paths: Dict[str, str]


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False
    except Exception:
        return True


def _read_tail(path: Path, max_lines: int) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        size = handle.tell()
        handle.seek(max(0, size - TAIL_READ_BYTES), os.SEEK_SET)
        data = handle.read().decode(errors="replace")
    return "\n".join(data.splitlines()[-max_lines:])


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def run_safe_core(
    command: list[str],
    *,
    base: Optional[str] = None,
    seconds: float = 5.0,
    tail_lines: int = SNAPSHOT_LINES,
    cwd: Optional[str] = None,
    shell: bool = False,
) -> Tuple[str, RunSafeData]:
    if not command:
        raise ValueError("run_safe: empty command")

    base_dir = Path(base).expanduser().resolve() if base else DEFAULT_BASE
    _mkdir(base_dir)
    run_uuid = str(uuid.uuid4())
    run_dir = _mkdir(base_dir / run_uuid)

    stdout_path = run_dir / "stdout.log"
    stderr_path = run_dir / "stderr.log"
    stdlog_path = run_dir / "stdlog.log"
    pid_path = run_dir / "pid"
    meta_path = run_dir / "meta.json"

    launch_display = (
        " ".join(shlex.quote(part) for part in command)
        if not shell
        else " ".join(command)
    )
    stdlog_path.write_text(f"[launch] {launch_display}\n")

    stdout_fh = stdout_path.open("ab", buffering=0)
    stderr_fh = stderr_path.open("ab", buffering=0)

    try:
        popen_cmd: Any = " ".join(command) if shell else command
        proc = Popen(
            popen_cmd,
            stdout=stdout_fh,
            stderr=stderr_fh,
            stdin=DEVNULL,
            shell=shell,
            cwd=cwd,
            text=False,
        )
    except Exception:
        stdout_fh.close()
        stderr_fh.close()
        raise

    pid_path.write_text(str(proc.pid))

    meta = {
        "uuid": run_uuid,
        "command": launch_display,
        "shell": shell,
        "started": True,
        "seconds": seconds,
        "tail_lines": tail_lines,
        "cwd": cwd,
    }
    _write_json(meta_path, meta)

    deadline = time.time() + seconds
    exited = False
    retcode: Optional[int] = None
    while time.time() < deadline:
        retcode = proc.poll()
        if retcode is not None:
            exited = True
            break
        time.sleep(0.05)

    stdout_tail = _read_tail(stdout_path, tail_lines)
    stderr_tail = _read_tail(stderr_path, tail_lines)
    stdlog_tail = _read_tail(stdlog_path, tail_lines)

    recon = None
    if not exited:
        recon = (
            "mcp call tail_until uuid="
            f"{run_uuid} follow=true until='ready|listening|started' timeout=120"
        )

    stdout_fh.close()
    stderr_fh.close()

    text = (
        f"UUID: {run_uuid}\n"
        f"Logs dir: {run_dir}\n"
        f"stdout tail:\n{stdout_tail}\n\n"
        f"stderr tail:\n{stderr_tail}\n\n"
        f"PID: {proc.pid}\n"
        f"Log files:\n  {stdout_path}\n  {stderr_path}\n  {stdlog_path}\n  {pid_path}\n"
    )
    if recon:
        text += f"\nRe-connect with:\n  {recon}\n"

    data: RunSafeData = {
        "uuid": run_uuid,
        "base_dir": str(base_dir),
        "run_dir": str(run_dir),
        "pid": proc.pid,
        "exited_in_preview": exited,
        "returncode": retcode,
        "seconds": seconds,
        "tail_lines": tail_lines,
        "log_paths": {
            "stdout": str(stdout_path),
            "stderr": str(stderr_path),
            "stdlog": str(stdlog_path),
            "pid": str(pid_path),
        },
        "meta_path": str(meta_path),
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
        "stdlog_tail": stdlog_tail,
        "recon_cmd": recon,
    }
    return text, data


def tail_until_core(
    uuid: str,
    *,
    base: Optional[str] = None,
    until: Optional[str] = None,
    timeout: Optional[float] = None,
    follow: bool = False,
    ctx: Context | None = None,
) -> Tuple[str, TailResult]:
    base_dir = Path(base).expanduser().resolve() if base else DEFAULT_BASE
    run_dir = base_dir / uuid
    out_path = run_dir / "stdout.log"
    err_path = run_dir / "stderr.log"
    slog_path = run_dir / "stdlog.log"
    pid_file = run_dir / "pid"

    pid: Optional[int] = None
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
        except Exception:
            pid = None

    pattern = re.compile(until) if until else None
    start = time.time()

    def _initial_pos(path: Path) -> int:
        return path.stat().st_size if path.exists() else 0

    positions = {
        out_path: _initial_pos(out_path),
        err_path: _initial_pos(err_path),
        slog_path: _initial_pos(slog_path),
    }

    matched = False

    def flush(path: Path, label: str) -> None:
        nonlocal matched
        if not path.exists():
            return
        with path.open("rb") as handle:
            handle.seek(positions[path])
            data = handle.read()
            positions[path] = handle.tell()
        if not data:
            return
        text = data.decode(errors="replace")
        if ctx:
            for line in text.splitlines():
                ctx.info(f"[{label}] {line}")
        if pattern and pattern.search(text):
            matched = True

    while True:
        for target, label in (
            (out_path, "stdout"),
            (err_path, "stderr"),
            (slog_path, "stdlog"),
        ):
            flush(target, label)
        if matched:
            break
        if timeout is not None and time.time() - start > timeout:
            break
        if pid is not None and not _alive(pid):
            for target, label in (
                (out_path, "stdout"),
                (err_path, "stderr"),
                (slog_path, "stdlog"),
            ):
                flush(target, label)
            break
        if not follow and pattern is None:
            break
        time.sleep(0.2)

    state = "unknown"
    if pid is not None:
        state = "alive" if _alive(pid) else "exited"

    text = (
        f"UUID: {uuid}\n"
        f"PID: {pid} ({state})\n"
        f"Log files:\n  {out_path}\n  {err_path}\n  {slog_path}\n"
    )
    if until:
        text += f"\nCondition {'met' if matched else 'not met'}: /{until}/"

    result: TailResult = {
        "uuid": uuid,
        "pid": pid,
        "state": state,
        "matched": matched,
        "until": until,
        "stdout_bytes": out_path.stat().st_size if out_path.exists() else 0,
        "stderr_bytes": err_path.stat().st_size if err_path.exists() else 0,
        "stdlog_bytes": slog_path.stat().st_size if slog_path.exists() else 0,
        "log_paths": {
            "stdout": str(out_path),
            "stderr": str(err_path),
            "stdlog": str(slog_path),
        },
    }
    return text, result


def run_safe_cmd(
    command: list[str],
    *,
    base: Optional[str] = None,
    seconds: float = 5.0,
    tail_lines: int = SNAPSHOT_LINES,
    cwd: Optional[str] = None,
    shell: bool = False,
) -> Tuple[str, RunSafeData]:
    return run_safe_core(
        command,
        base=base,
        seconds=seconds,
        tail_lines=tail_lines,
        cwd=cwd,
        shell=shell,
    )


def tail_until_uuid(
    uuid: str,
    *,
    base: Optional[str] = None,
    until: Optional[str] = None,
    timeout: Optional[float] = None,
    follow: bool = False,
    ctx: Context | None = None,
) -> Tuple[str, TailResult]:
    return tail_until_core(
        uuid,
        base=base,
        until=until,
        timeout=timeout,
        follow=follow,
        ctx=ctx,
    )
