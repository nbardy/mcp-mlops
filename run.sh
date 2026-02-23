#!/bin/bash

echo "⚔️  MLOps Arena"
echo "Starting modal serve in background..."
echo ""

# Kill any existing process
pkill -f "modal serve arena.py" 2>/dev/null

# Start Modal serve in background
# Modal will handle all dependencies remotely
modal serve arena.py > arena.log 2>&1 &
PID=$!

echo "✓ Running (PID: $PID)"
echo "✓ Logs: tail -f arena.log"
echo "✓ URL: http://localhost:8000"
echo "✓ Kill: kill $PID"
echo ""

# Save PID for later
echo $PID > .arena.pid

echo "✓ Arena launching..."
echo ""
echo "Check logs with: tail -f arena.log"