#!/bin/bash

echo "================================================"
echo "Monte Carlo Portfolio Simulation Setup"
echo "================================================"

# Check for Python
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.7+"
    exit 1
fi

echo "✅ Python 3 found: $(python3 --version)"

# Check for CUDA
if ! command -v nvcc &> /dev/null; then
    echo "❌ CUDA not found. Please install CUDA Toolkit"
    echo "   Download from: https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

echo "✅ CUDA found: $(nvcc --version | head -n 1)"

# Create virtual environment
echo ""
echo "Creating Python virtual environment..."
python3 -m venv venv

# Activate virtual environment
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Compile CUDA code
echo ""
echo "Compiling CUDA code..."
make clean
make

echo ""
echo "================================================"
echo "✅ Setup Complete!"
echo "================================================"
echo ""
echo "To run the simulation:"
echo "  1. Activate virtual environment: source venv/bin/activate"
echo "  2. Run simulation: python3 monte_carlo_viz.py"
echo ""
echo "Or simply run: make run"