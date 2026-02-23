#!/bin/bash
# Quick setup script for MCP server
# Run this if the MCP server stops working or after a fresh clone

set -e  # Exit on error

echo "🔧 Setting up MCP server environment..."

# Navigate to project directory
cd "$(dirname "$0")"

# Check if venv exists
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv .venv
else
    echo "✓ Virtual environment exists"
fi

# Install dependencies
echo "📥 Installing dependencies..."
.venv/bin/python3 -m pip install --upgrade pip
.venv/bin/python3 -m pip install -e .

# Verify MCP SDK
echo "🔍 Verifying MCP SDK installation..."
if .venv/bin/python3 -c "from mcp.server.fastmcp import FastMCP; from mcp.server import stdio" 2>/dev/null; then
    echo "✅ MCP SDK installed successfully"
else
    echo "❌ MCP SDK verification failed"
    exit 1
fi

# Check .mcp.json
echo "🔍 Checking Claude Code configuration..."
if [ -f ".mcp.json" ]; then
    if grep -q ".venv/bin/python3" .mcp.json; then
        echo "✅ .mcp.json correctly configured"
    else
        echo "⚠️  .mcp.json may need updating to use .venv/bin/python3"
        echo "   See .claude/README.md for details"
    fi
else
    echo "⚠️  .mcp.json not found"
    echo "   Creating it now..."
    cat > .mcp.json <<EOF
{
  "mcpServers": {
    "run-safe-tools": {
      "command": "$(pwd)/.venv/bin/python3",
      "args": ["$(pwd)/mcp_run_safe_server.py"],
      "env": {}
    }
  }
}
EOF
    echo "✅ Created .mcp.json"
fi

echo ""
echo "✅ Setup complete!"
echo ""
echo "Next steps:"
echo "1. If Claude Code is running, restart it: exit, then 'claude'"
echo "2. Verify with: /mcp"
echo "3. You should see 'run-safe-tools' with 2 tools"
echo ""
echo "📖 For troubleshooting, see: MCP_SETUP_TROUBLESHOOTING.md"
