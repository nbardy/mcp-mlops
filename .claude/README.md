# Claude Code Configuration

This directory contains configuration for Claude Code integration.

## Files

### `settings.json`
**This file contains Claude Code settings but NOT MCP server configuration.**

⚠️ **MCP servers are configured in `../.mcp.json` (project root), NOT here!**

### ⭐ IMPORTANT: MCP Configuration Location

The correct location for MCP server configuration is `../.mcp.json` in the project root.

Current MCP configuration (in `../.mcp.json`):
```json
{
  "mcpServers": {
    "run-safe-tools": {
      "command": "/Users/nicholasbardy/git/mlops_mcp/.venv/bin/python3",
      "args": ["/Users/nicholasbardy/git/mlops_mcp/mcp_run_safe_server.py"],
      "env": {}
    }
  }
}
```

**CRITICAL NOTES:**
- MCP servers go in `.mcp.json` in project root, NOT in `.claude/settings.json`
- `command` MUST point to the venv's python3: `.venv/bin/python3`
- Do NOT use system python3 or `python` command
- Use absolute paths, not relative paths
- After editing `.mcp.json`, restart Claude Code for changes to take effect

### `settings.local.json`
Auto-generated file for tool permissions. Do not manually edit unless you need to update permissions.

## Troubleshooting

If `/mcp` command shows "No MCP servers configured":
1. Verify `settings.json` uses full path to `.venv/bin/python3`
2. Check dependencies are installed: `.venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; print('OK')"`
3. Reinstall if needed: `.venv/bin/python3 -m pip install -e .`
4. Restart Claude Code

See `../MCP_SETUP_TROUBLESHOOTING.md` for comprehensive troubleshooting guide.

## Last Updated
October 23, 2024 - Fixed MCP server configuration to use venv python
