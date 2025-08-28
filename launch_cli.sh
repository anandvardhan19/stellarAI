#!/bin/bash

# StellarAI CLI Launcher
# Quick launcher script for the StellarAI interactive interface

echo "🚀 Starting StellarAI Interactive CLI..."
echo "📁 Working directory: $(pwd)"

# Activate virtual environment if it exists
if [ -d ".venv" ]; then
    echo "🔧 Activating virtual environment..."
    source .venv/bin/activate
fi

# Check if we're in the right directory
if [ ! -f "stellarai_cli.py" ]; then
    echo "❌ Error: stellarai_cli.py not found"
    echo "📂 Please run this script from the StellarAI root directory"
    echo "   cd /Users/anandvardhan/stellarAI"
    exit 1
fi

# Launch the CLI
echo "✅ Launching StellarAI CLI..."
echo ""
python3 stellarai_cli.py
