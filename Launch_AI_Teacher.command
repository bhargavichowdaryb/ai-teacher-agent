#!/bin/bash
# ============================================
# 🎓 AI Teacher Agent — Mac Launcher
# Double-click this file to start the app
# ============================================

# Go to the folder where this script lives
cd "$(dirname "$0")"

echo ""
echo "🎓 AI Teacher Agent"
echo "=================================="

# Check Python
if ! command -v python3 &>/dev/null; then
  echo "❌ Python3 not found. Please install from https://python.org"
  read -p "Press Enter to exit..."
  exit 1
fi

# Install flask if needed
if ! python3 -c "import flask" 2>/dev/null; then
  echo "📦 Installing Flask (first-time setup, takes ~30 seconds)..."
  pip3 install flask
fi

echo ""
echo "✅ Starting server..."
echo "🌐 Opening http://localhost:5000 in your browser"
echo ""
echo "   To stop: press Ctrl+C in this window"
echo "=================================="
echo ""

# Open browser after 2 seconds
sleep 2 && open "http://localhost:5000" &

# Run the app
python3 demo_app.py
