# MCP Servers - Quick Start Guide

## ✅ Status: Both Servers Working

After fixing the "Unknown transport" error, both MCP servers are now operational:

- ✅ **run-safe-tools** - Safe command execution with timeout/monitoring
- ✅ **mlops-modal-jobs** - Modal job management with W&B tracking

## Using the Servers in Claude Code

After restarting Claude Code, you can use the MCP tools naturally in conversation:

### Example: Using run-safe-tools

```
Can you run this command safely with a 30 second timeout?
npm test
```

Claude Code will use the `run_safe` tool to execute the command with proper timeout and error handling.

### Example: Using mlops-modal-jobs

```
Launch a DiT training job on Modal with tags: diffusion, validation-logging
```

Claude Code will:
1. Use `launch_job` to start the Modal job
2. Capture the Modal dashboard URL
3. Track the W&B run URL when it becomes available
4. Store everything in `~/.mcp_mlops/runs/`

```
Show me the latest 5 jobs
```

Claude Code will use `see_latest_jobs` to display recent runs.

```
Get details for run ID abc-123-def
```

Claude Code will use `job_details` to fetch complete information about that run.

## Available Tools

### run-safe-tools

| Tool | Description |
|------|-------------|
| `run_safe` | Execute shell commands safely with timeout |
| `tail_until` | Monitor logs until pattern matches or timeout |

### mlops-modal-jobs

| Tool | Description |
|------|-------------|
| `launch_job` | Launch Modal job, capture URLs |
| `run_job` | Alias for launch_job |
| `see_latest_jobs` | Show latest N jobs from index |
| `list_all_jobs` | Concise table of recent jobs |
| `job_details` | Get aggregated details for a run |
| `refresh_job` | Refresh single run status |
| `refresh_jobs` | Refresh multiple running jobs |
| `search_logs` | Regex search across logs |

## Quick Command Reference

### ⚡ Verify Setup
```bash
.venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; print('OK')"
```

### 🔧 Reinstall Dependencies
```bash
.venv/bin/python3 -m pip install -e .
```

### 📋 Check Configuration
```bash
cat .mcp.json | grep command
# Should show: "command": "/Users/nicholasbardy/git/mlops_mcp/.venv/bin/python3"
```

### 🚀 Automated Setup
```bash
./setup_mcp.sh
```

### 🔁 After Changes
Always:
1. Exit Claude Code
2. Run `claude` to restart
3. Verify with `/mcp`

### 🚨 Emergency Reset
```bash
rm -rf .venv
python3 -m venv .venv
.venv/bin/python3 -m pip install -e .
# Then restart Claude Code
```

### Common Fixes

| Problem | Solution |
|---------|----------|
| No MCP servers | Check `.mcp.json` (project root!) uses `.venv/bin/python3` |
| Import errors | Run: `.venv/bin/python3 -m pip install -e .` |
| Venv broken | Delete `.venv` and recreate: `python3 -m venv .venv` |
| Still broken | Run: `./setup_mcp.sh` |

## Configuration Files

- **`.mcp.json`** - MCP server configuration (project root)
- **`MCP_SERVERS.md`** - Comprehensive documentation
- **`MCP_QUICKSTART.md`** - This file (quick reference + setup commands)

## Troubleshooting

If a server fails to connect:

1. **Check Claude Code MCP UI**: Run `/mcp` to see server status
2. **View logs**:
   ```bash
   ls ~/Library/Caches/claude-cli-nodejs/-Users-nicholasbardy-git-mlops-mcp/
   ```
3. **Test manually**:
   ```bash
   echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"1.0.0","capabilities":{},"clientInfo":{"name":"test","version":"1.0"}}}' | \
   .venv/bin/python3 mcp_run_safe_server.py
   ```
4. **Verify dependencies**:
   ```bash
   .venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; print('OK')"
   .venv/bin/python3 -c "from llm_tools.core import run_safe_cmd; print('OK')"
   ```

## Next Steps

1. **Restart Claude Code** to pick up the fixed servers
2. Try the example prompts above
3. Explore the tools naturally in conversation
4. Read `MCP_SERVERS.md` for detailed documentation

## What Was Fixed

**Problem**: `run-safe-tools` was failing with `ValueError: Unknown transport`

**Solution**: Changed from manual stdio stream handling to proper FastMCP pattern:
```python
# ✅ Correct
def cli():
    mcp.run(transport="stdio")
```

See `MCP_SERVERS.md` → "What We Learned" section for full details.
