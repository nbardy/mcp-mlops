#!/bin/bash
set -e

# Generate unique run ID
RUN_ID=$(python3 -c "import uuid; print(str(uuid.uuid4()))")
PROJECT="dit-val-logging"
RUN_DIR="$HOME/.mcp_mlops/runs/$PROJECT/$RUN_ID"

echo "=========================================="
echo "Launching DiT Training via MCP"
echo "=========================================="
echo "Run ID: $RUN_ID"
echo "Project: $PROJECT"
echo ""

# Create MCP directory structure
mkdir -p "$RUN_DIR/logs"
mkdir -p "$RUN_DIR/metadata"
mkdir -p "$RUN_DIR/inputs"

# Store input configuration
cat > "$RUN_DIR/inputs/config.json" << CONFIG_EOF
{
  "modal_entry": "train_dit.py::main",
  "modal_args": ["--num-samples", "200", "--num-epochs", "3", "--batch-size", "32"],
  "tags": ["diffusion", "julia-sets", "validation-logging"],
  "timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
CONFIG_EOF

# Create initial metadata
cat > "$RUN_DIR/metadata/summary.json" << METADATA_EOF
{
  "run_id": "$RUN_ID",
  "movie_id": "$PROJECT",
  "status": "QUEUED",
  "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "modal_url": null,
  "wandb_url": null,
  "tags": ["diffusion", "julia-sets", "validation-logging"]
}
METADATA_EOF

echo "✓ Created MCP directory: $RUN_DIR"

# Launch Modal job in background
echo ""
echo "Launching Modal job..."
modal run train_dit.py::main --num-samples 200 --num-epochs 3 --batch-size 32 > "$RUN_DIR/logs/modal.log" 2>&1 &
MODAL_PID=$!

echo "✓ Modal job launched (PID: $MODAL_PID)"
echo "  Status: LOADING"

# Update metadata with PID
cat > "$RUN_DIR/metadata/summary.json" << METADATA_EOF
{
  "run_id": "$RUN_ID",
  "movie_id": "$PROJECT",
  "status": "LOADING",
  "pid": $MODAL_PID,
  "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "modal_url": null,
  "wandb_url": null,
  "tags": ["diffusion", "julia-sets", "validation-logging"]
}
METADATA_EOF

# Wait for Modal URL to appear in logs
echo ""
echo "Waiting for Modal initialization..."
MAX_WAIT=60
ELAPSED=0
while [ $ELAPSED -lt $MAX_WAIT ]; do
    if grep -q "https://modal.com/apps/" "$RUN_DIR/logs/modal.log" 2>/dev/null; then
        MODAL_URL=$(grep -o 'https://modal.com/apps/[^ ]*' "$RUN_DIR/logs/modal.log" | head -1)
        echo "✓ Modal URL found: $MODAL_URL"
        
        # Update metadata with URL
        cat > "$RUN_DIR/metadata/summary.json" << METADATA_EOF
{
  "run_id": "$RUN_ID",
  "movie_id": "$PROJECT",
  "status": "RUNNING",
  "pid": $MODAL_PID,
  "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "modal_url": "$MODAL_URL",
  "wandb_url": null,
  "tags": ["diffusion", "julia-sets", "validation-logging"]
}
METADATA_EOF
        break
    fi
    sleep 2
    ELAPSED=$((ELAPSED + 2))
done

echo ""
echo "=========================================="
echo "MCP Job Tracking Active"
echo "=========================================="
echo "Run ID: $RUN_ID"
echo "Modal URL: $MODAL_URL"
echo "Log Path: $RUN_DIR/logs/modal.log"
echo "Status: RUNNING"
echo ""
echo "To monitor progress:"
echo "  tail -f $RUN_DIR/logs/modal.log"
echo ""
echo "Job is running in background (PID: $MODAL_PID)"
echo "=========================================="

# Add to runs index
INDEX_FILE="$HOME/.mcp_mlops/runs_index.jsonl"
mkdir -p "$HOME/.mcp_mlops"
touch "$INDEX_FILE"

cat >> "$INDEX_FILE" << INDEX_EOF
{"run_id": "$RUN_ID", "movie_id": "$PROJECT", "status": "RUNNING", "created_at": "$(date -u +%Y-%m-%dT%H:%M:%SZ)", "modal_url": "$MODAL_URL", "tags": ["diffusion", "julia-sets", "validation-logging"]}
INDEX_EOF

echo "✓ Added to runs index: $INDEX_FILE"
