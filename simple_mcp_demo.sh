#!/bin/bash
# Simple demo showing MCP-style job tracking

echo "============================================================"
echo "DEMO: MCP-Style Job Launch & Tracking with Modal"
echo "============================================================"
echo ""
echo "This demonstrates what the MCP server does internally:"
echo "1. Launch Modal job and capture output"
echo "2. Extract URLs from logs"
echo "3. Track job status"
echo "4. Store metadata"
echo ""

# Create run directory structure (like MCP server does)
RUN_ID=$(uuidgen | tr '[:upper:]' '[:lower:]')
RUN_DIR="$HOME/.mcp_mlops/runs/demo-project/$RUN_ID"
mkdir -p "$RUN_DIR/logs" "$RUN_DIR/metadata" "$RUN_DIR/inputs"

echo "📦 Step 1: Launching Modal job..."
echo "   Run ID: $RUN_ID"
echo "   Entry point: linear_training.py::main"
echo "   Args: --steps 150 --lr 0.1"
echo "   Log file: $RUN_DIR/logs/modal.log"
echo ""

# Launch modal run in background and capture output (like MCP server does)
modal run linear_training.py::main --steps 150 --lr 0.1 > "$RUN_DIR/logs/modal.log" 2>&1 &
MODAL_PID=$!

# Save metadata (like MCP server does)
cat > "$RUN_DIR/metadata/summary.json" <<EOF
{
  "run_id": "$RUN_ID",
  "created_at": "$(date -u +%Y-%m-%dT%H:%M:%S+00:00)",
  "status": "RUNNING",
  "pid": $MODAL_PID,
  "command": ["modal", "run", "linear_training.py::main", "--steps", "150", "--lr", "0.1"],
  "tags": ["demo", "mcp-test"],
  "movie_id": "demo-project"
}
EOF

echo "⏳ Step 2: Job running (PID: $MODAL_PID)..."
echo "   Waiting for Modal URL to appear in logs..."
echo ""

# Wait and tail logs for URL (like MCP server does)
sleep 5
timeout=30
elapsed=0

while [ $elapsed -lt $timeout ]; do
    if [ -f "$RUN_DIR/logs/modal.log" ]; then
        MODAL_URL=$(grep -o 'https://modal.com/apps/[^ ]*' "$RUN_DIR/logs/modal.log" | head -1)
        if [ ! -z "$MODAL_URL" ]; then
            echo "✅ Found Modal URL: $MODAL_URL"
            break
        fi
    fi
    sleep 2
    elapsed=$((elapsed + 2))
done

echo ""
echo "🔍 Step 3: Job status check..."
if ps -p $MODAL_PID > /dev/null 2>&1; then
    echo "   Status: RUNNING (process still active)"
else
    echo "   Status: COMPLETED (process finished)"
fi

echo ""
echo "📋 Step 4: Job metadata and logs..."
echo "   Run directory: $RUN_DIR"
echo "   Metadata: $RUN_DIR/metadata/summary.json"
echo "   Logs: $RUN_DIR/logs/modal.log"
echo ""

# Show recent jobs (like MCP server's see_latest_jobs)
echo "📊 Step 5: Recent jobs in MCP database..."
if [ -f "$HOME/.mcp_mlops/runs_index.jsonl" ]; then
    echo "   Index file: ~/.mcp_mlops/runs_index.jsonl"
    echo "   Recent entries:"
    tail -3 "$HOME/.mcp_mlops/runs_index.jsonl" | jq -r '"   - " + .run_id[0:8] + "... (" + .status + ") " + .created_at' 2>/dev/null || tail -3 "$HOME/.mcp_mlops/runs_index.jsonl"
fi

echo ""
echo "⏳ Waiting for job to complete..."
wait $MODAL_PID
EXIT_CODE=$?

echo ""
echo "============================================================"
echo "✅ Demo complete!"
echo "   Exit code: $EXIT_CODE"
echo "   Full logs: tail $RUN_DIR/logs/modal.log"
echo "============================================================"
