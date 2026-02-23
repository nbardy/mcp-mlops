#!/bin/bash
# MLOps Arena Launcher

echo "🛑 Stopping any existing arena servers..."
pkill -f "modal serve arena" 2>/dev/null || true
sleep 1

echo "🚀 Starting MLOps Arena..."
modal serve arena_localhost.py > arena.log 2>&1 &
ARENA_PID=$!
echo $ARENA_PID > .arena.pid

echo "⏳ Waiting for server to start..."
sleep 10

echo ""
echo "✅ Arena is running! (PID: $ARENA_PID)"
echo ""
echo "📍 Your arena URL:"
grep "Created web function" arena.log | grep -o "https://[^ ]*" || echo "   (check arena.log for URL)"
echo ""
echo "📊 Status endpoint:"
grep "Created web function" arena.log | grep -o "https://[^ ]*" | sed 's/$/\/api\/status/' || true
echo ""
echo "📝 View logs: tail -f arena.log"
echo "🛑 Stop server: pkill -f 'modal serve arena'"
echo ""
