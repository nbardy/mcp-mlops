# MCP Servers Documentation

This project contains two FastMCP servers for MLOps workflows.

## Quick Start

Both servers are configured in `.mcp.json`:

```json
{
  "mcpServers": {
    "run-safe-tools": {
      "command": "/Users/nicholasbardy/git/mlops_mcp/.venv/bin/python3",
      "args": ["/Users/nicholasbardy/git/mlops_mcp/mcp_run_safe_server.py"],
      "env": {}
    },
    "mlops-modal-jobs": {
      "command": "/Users/nicholasbardy/git/mlops_mcp/.venv/bin/python3",
      "args": ["/Users/nicholasbardy/git/mlops_mcp/mlops_mcp_server.py"],
      "env": {}
    }
  }
}
```

Restart Claude Code after making changes to `.mcp.json`.

## Server 1: run-safe-tools

**File**: `mcp_run_safe_server.py`

### Purpose
Exposes utilities for safely running shell commands with timeout, capturing output, and tailing logs until specific conditions are met.

### Tools
- `run_safe`: Execute shell commands safely with timeout and error handling
- `tail_until`: Monitor log output until regex pattern matches or timeout

### Use Cases
- Running long-running commands with automatic timeout
- Monitoring command output in real-time
- Waiting for specific log patterns before proceeding

### Example Usage (from Claude Code)
```
Can you run this command safely with a 30 second timeout?
```

## Server 2: mlops-modal-jobs

**File**: `mlops_mcp_server.py`

### Purpose
Manages Modal.com job launches, tracks runs, and provides job monitoring capabilities with W&B integration.

### Tools

#### Job Management
- `launch_job`: Launch a Modal job and capture URLs (Modal dashboard + W&B run)
- `run_job`: Alias for `launch_job`
- `see_latest_jobs`: Show the latest N jobs from local index
- `list_all_jobs`: Print concise table of recent jobs with status and URLs

#### Job Details & Monitoring
- `job_details`: Get aggregated details for a specific run
- `refresh_job`: Refresh a single run by re-reading logs
- `refresh_jobs`: Refresh top K running jobs
- `search_logs`: Regex search across logs with context windows

#### Reporting (Future)
- `request_report`: Queue a report request
- `view_report`: Lookup a report

### Storage Structure
```
~/.mcp_mlops/
├── runs_index.jsonl          # Index of all jobs
├── report_queue.jsonl        # Pending reports
└── runs/
    └── <run-id>/
        ├── metadata.json     # Job metadata
        ├── summary.json      # Final status/results
        └── logs/
            ├── modal.log     # Modal output
            └── wandb.log     # W&B output
```

### Example Usage (from Claude Code)
```
Launch a DiT training job on Modal with these tags: diffusion, julia-sets
```

## Critical: FastMCP Running Pattern

### ✅ CORRECT Pattern

Both servers use the correct FastMCP pattern:

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("MyServer")

# ... register tools, resources, prompts ...

def cli() -> None:
    """Run the MCP server."""
    mcp.run(transport="stdio")

if __name__ == "__main__":
    cli()
```

### ❌ INCORRECT Pattern

**DO NOT** use this pattern - it will fail with `ValueError: Unknown transport`:

```python
# WRONG! Don't do this!
import asyncio
from mcp.server import stdio as mcp_stdio

async def _run_stdio():
    async with mcp_stdio.stdio_server() as (reader, writer):
        await mcp.run(reader, writer)  # ERROR: run() doesn't accept streams!

if __name__ == "__main__":
    asyncio.run(_run_stdio())
```

### Why This Matters

- **FastMCP.run()** expects a transport name (`"stdio"`, `"sse"`, `"streamable-http"`), **NOT** stream objects
- FastMCP handles the stdio transport layer automatically
- Manual stream handling causes: `ValueError: Unknown transport: MemoryObjectReceiveStream`

### Troubleshooting

#### Quick Diagnostics

If either server fails to connect in Claude Code:

1. **Check the error logs**:
   ```bash
   ls -la ~/Library/Caches/claude-cli-nodejs/-Users-nicholasbardy-git-mlops-mcp/
   ```

2. **Verify dependencies**:
   ```bash
   .venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; print('OK')"
   ```

3. **Test server manually**:
   ```bash
   echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"1.0.0","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}' | .venv/bin/python3 mcp_run_safe_server.py
   ```

4. **Check .mcp.json** points to the venv's python3, not system python3

5. **Restart Claude Code** after any config changes

#### Common Issues & Solutions

##### Issue 1: "No MCP servers configured"

**Symptoms:**
- `/mcp` command shows no servers
- MCP server doesn't appear in Claude Code

**Solutions:**

**A. Using system python3 instead of venv python3**
```bash
# Check your .mcp.json
cat .mcp.json | grep command

# Should show:
# "command": "/Users/nicholasbardy/git/mlops_mcp/.venv/bin/python3"
# NOT: "command": "python3" or "command": "python"
```

Fix: Update `.mcp.json` to use full venv path, then restart Claude Code.

**B. Dependencies not installed in venv**
```bash
# Test if mcp is available
.venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; print('OK')"

# If it fails with ModuleNotFoundError, reinstall:
.venv/bin/python3 -m pip install -e .
```

**C. Venv is broken/corrupted**
```bash
# Recreate venv from scratch
rm -rf .venv
python3 -m venv .venv
.venv/bin/python3 -m pip install -e .
```

**D. Wrong file edited**
- `.mcp.json` - **CORRECT** - MCP server config
- `.claude/settings.json` - Old location (now uses .mcp.json)
- `.claude/settings.local.json` - Wrong - Only for permissions

##### Issue 2: "Install modelcontextprotocol" Error

**Symptoms:**
- Server tries to start but fails immediately
- Error message says to install modelcontextprotocol

**Cause:**
The `mcp` package is not installed in the Python environment being used.

**Solution:**
```bash
# Install dependencies
.venv/bin/python3 -m pip install mcp>=1.0.0

# Or reinstall full project
.venv/bin/python3 -m pip install -e .

# Verify
.venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; print('Success')"
```

##### Issue 3: pip install fails with "externally-managed-environment"

**Symptoms:**
```
error: externally-managed-environment
× This environment is externally managed
```

**Cause:**
Trying to install packages in system Python (protected by Homebrew on macOS).

**Solution:**
Always use the venv:
```bash
# Don't do this:
pip install -e .  # ❌ Uses system python

# Do this instead:
.venv/bin/python3 -m pip install -e .  # ✅ Uses venv python
```

##### Issue 4: Multiple top-level packages error

**Symptoms:**
```
error: Multiple top-level packages discovered in a flat-layout: ['llm_tools', 'mcp_local_stub']
```

**Cause:**
`pyproject.toml` is missing package discovery configuration.

**Solution:**
Already fixed! The `pyproject.toml` now includes:
```toml
[tool.setuptools.packages.find]
include = ["llm_tools*", "mcp_local_stub*"]
```

#### Verification Checklist

Run these commands to verify everything is set up correctly:

```bash
# 1. Check venv exists
ls -la .venv/bin/python3
# Should show: .venv/bin/python3 -> /opt/homebrew/opt/python@X.XX/bin/pythonX.XX

# 2. Check mcp package is installed
.venv/bin/python3 -m pip list | grep mcp
# Should show: mcp  1.X.X

# 3. Check MCP imports work
.venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; from mcp.server import stdio; print('✓ All imports OK')"
# Should print: ✓ All imports OK

# 4. Check .mcp.json
cat .mcp.json | grep command
# Should show: "command": "/Users/nicholasbardy/git/mlops_mcp/.venv/bin/python3",

# 5. Test server starts (Ctrl+C to exit)
.venv/bin/python3 mcp_run_safe_server.py
# Should NOT show any import errors
```

## Development Notes

### Adding New Tools

Add tools using the `@mcp.tool()` decorator:

```python
@mcp.tool()
def my_tool(arg1: str, arg2: int) -> str:
    """Tool description for LLM."""
    return f"Result: {arg1} {arg2}"
```

### Context Access

Tools can access context for logging, progress, etc:

```python
from mcp.server.fastmcp import Context
from mcp.server.session import ServerSession

@mcp.tool()
async def long_task(ctx: Context[ServerSession, None]) -> str:
    await ctx.info("Starting task...")
    await ctx.report_progress(0.5, 1.0, "Halfway done")
    return "Complete"
```

### Running Servers Directly

For testing outside Claude Code:

```bash
# Run with stdio (default)
.venv/bin/python3 mcp_run_safe_server.py

# Or via the MCP CLI
uv run mcp dev mcp_run_safe_server.py
```

## What We Learned

### 2025-10-23: Fixed "Unknown transport" Error

**Problem**: `run-safe-tools` server was failing with `ValueError: Unknown transport: MemoryObjectReceiveStream`

**Root Cause**: The server was using an incorrect pattern for running FastMCP - manually handling stdio streams instead of letting FastMCP handle the transport.

**Solution**: Changed from:
```python
async def _run_stdio():
    async with mcp_stdio.stdio_server() as (reader, writer):
        await mcp.run(reader, writer)  # WRONG!
```

To:
```python
def cli():
    mcp.run(transport="stdio")  # CORRECT!
```

**Key Insight**: FastMCP's `run()` method is designed to accept a transport name string and handle all the low-level transport setup internally. You should never manually create or pass stream objects to `run()`.

**Where to Look**:
- `mcp_run_safe_server.py:120-143` - cli() function with detailed comments
- `mcp_run_safe_server.py:1-72` - Module docstring with pattern documentation
- `mlops_mcp_server.py:809-817` - cli() function with comments

**Prevention**: Both server files now have extensive inline comments and docstring documentation explaining the correct pattern and why the incorrect pattern fails.

## References

- [MCP Python SDK Documentation](https://modelcontextprotocol.github.io/python-sdk/)
- [MCP Specification](https://spec.modelcontextprotocol.io/)
- Project `.mcp.json` configuration
- Server implementations: `mcp_run_safe_server.py`, `mlops_mcp_server.py`
