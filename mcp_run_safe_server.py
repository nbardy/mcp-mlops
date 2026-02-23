"""FastMCP server exposing run_safe and tail_until tools.

IMPORTANT SETUP REQUIREMENTS:
==============================
This MCP server requires the following dependencies to be installed in the Python environment:
  - mcp>=1.0.0 (Model Context Protocol SDK)
  - llm_tools (local package with run_safe and tail_until implementations)

VIRTUAL ENVIRONMENT SETUP:
--------------------------
This server MUST run in the project's virtual environment (.venv) to have access to all dependencies.

To set up:
  1. Create/activate venv: python3 -m venv .venv && source .venv/bin/activate
  2. Install this package: pip install -e .
     (This installs mcp, llm_tools, and all other dependencies from pyproject.toml)

CLAUDE CODE INTEGRATION:
-------------------------
To use this server with Claude Code, configure .mcp.json in the PROJECT ROOT:

{
  "mcpServers": {
    "run-safe-tools": {
      "command": "/absolute/path/to/project/.venv/bin/python3",
      "args": ["/absolute/path/to/project/mcp_run_safe_server.py"],
      "env": {}
    }
  }
}

⚠️ CRITICAL:
  - MCP config goes in .mcp.json at PROJECT ROOT, NOT in .claude/settings.json!
  - Use the VENV's python3 (/path/to/.venv/bin/python3), not system python3!

TROUBLESHOOTING:
----------------
If the server fails to start in Claude Code:
  1. Verify dependencies: .venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; print('OK')"
  2. Test server manually: echo '{}' | .venv/bin/python3 mcp_run_safe_server.py
  3. Check .mcp.json (project root) points to .venv/bin/python3 (not system python3)
  4. Restart Claude Code after config changes

If you see "Install modelcontextprotocol" error:
  - The fallback stub is activating because mcp package is not installed
  - Solution: Install dependencies with: .venv/bin/python3 -m pip install -e .

If you see "Unknown transport: MemoryObjectReceiveStream" error:
  - This means the server is using incorrect pattern for running FastMCP
  - FastMCP's run() method expects a transport name, NOT stream objects
  - Correct pattern: mcp.run(transport="stdio")
  - See the cli() function at bottom of this file for the correct implementation

FASTMCP RUNNING PATTERN:
------------------------
✅ CORRECT (this file):
    def cli():
        mcp.run(transport="stdio")

    if __name__ == "__main__":
        cli()

❌ INCORRECT (causes "Unknown transport" error):
    async def _run_stdio():
        async with mcp_stdio.stdio_server() as (reader, writer):
            await mcp.run(reader, writer)  # ERROR!

    if __name__ == "__main__":
        asyncio.run(_run_stdio())

The FastMCP.run() method handles stdio transport internally. Do not manually manage streams!
"""

from __future__ import annotations

import asyncio

try:  # Prefer official SDK when available.
    from mcp.server.fastmcp import FastMCP, Context
except Exception:  # pragma: no cover - fallback for test stubs
    from mcp_local_stub.server.fastmcp import FastMCP  # type: ignore

    class Context:  # type: ignore
        def info(self, message: str) -> None:
            pass

    class _DummyStdIoContext:
        async def __aenter__(self):
            raise RuntimeError("Install modelcontextprotocol to run the server.")

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _DummySTDIO:
        def stdio_server(self) -> _DummyStdIoContext:
            return _DummyStdIoContext()

    mcp_stdio = _DummySTDIO()

from llm_tools.core import RunSafeData, TailResult, run_safe_cmd, tail_until_uuid

mcp = FastMCP("run-safe-tools")


@mcp.tool()
def run_safe(
    command: list[str],
    base: str | None = None,
    seconds: float = 5.0,
    tail_lines: int = 200,
    cwd: str | None = None,
    shell: bool = False,
) -> tuple[str, RunSafeData]:
    """Start a command with UUID-scoped logs and return snapshot data."""
    return run_safe_cmd(
        command,
        base=base,
        seconds=seconds,
        tail_lines=tail_lines,
        cwd=cwd,
        shell=shell,
    )


@mcp.tool()
def tail_until(
    uuid: str,
    base: str | None = None,
    until: str | None = None,
    timeout: float | None = None,
    follow: bool = False,
    ctx: Context | None = None,
) -> tuple[str, TailResult]:
    """Tail logs for a run until regex matches, command exits, or timeout."""
    return tail_until_uuid(
        uuid,
        base=base,
        until=until,
        timeout=timeout,
        follow=follow,
        ctx=ctx,
    )


def cli() -> None:
    """Run the MCP server using stdio transport.

    IMPORTANT: FastMCP handles the stdio transport layer automatically.
    DO NOT manually handle stdio streams with mcp_stdio.stdio_server() or asyncio.run().

    Correct pattern (this file):
        def cli():
            mcp.run(transport="stdio")

    Incorrect pattern (causes "Unknown transport" error):
        async def _run_stdio():
            async with mcp_stdio.stdio_server() as (reader, writer):
                await mcp.run(reader, writer)  # ERROR: mcp.run() doesn't accept streams!
        asyncio.run(_run_stdio())

    The run() method expects a transport name ("stdio", "sse", "streamable-http"),
    NOT stream objects. FastMCP creates and manages the streams internally.
    """
    mcp.run(transport="stdio")


if __name__ == "__main__":
    cli()
