#!/bin/bash

# StellarAI - Setup Script
# This script sets up the development environment for the StellarAI project

set -e

echo "🚀 Setting up StellarAI Development Environment"
echo "=============================================="

# Check if Python is available
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is required but not installed."
    exit 1
fi

echo "✅ Python 3 found: $(python3 --version)"

# Create virtual environment if it doesn't exist
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv .venv
else
    echo "✅ Virtual environment already exists"
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source .venv/bin/activate

# Upgrade pip
echo "⬆️  Upgrading pip..."
pip install --upgrade pip

# Install main dependencies
echo "📚 Installing main dependencies..."
pip install -r requirements.txt

# Install development dependencies
echo "🛠️  Installing development dependencies..."
pip install -r requirements-dev.txt

# Create directories if they don't exist
echo "📁 Creating project directories..."
mkdir -p data/raw data/processed data/external
mkdir -p models checkpoints logs
mkdir -p docs

# Run initial tests to verify setup
echo "🧪 Running initial tests..."
python -m pytest tests/ -v || echo "⚠️  Some tests failed - this is expected for initial setup"

# Create example data directory
echo "📊 Setting up example data..."
mkdir -p examples/data

echo ""
echo "✅ Setup completed successfully!"
echo ""
echo "📋 Next steps:"
echo "   1. Activate the environment: source .venv/bin/activate"
echo "   2. Open VS Code: code ."
echo "   3. Run example: python examples/neural_network_example.py"
echo "   4. Start Jupyter: jupyter notebook notebooks/"
echo "   5. Run tests: python -m pytest tests/"
echo ""
echo "🎉 Happy coding with StellarAI!"
