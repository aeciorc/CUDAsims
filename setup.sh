#!/bin/bash



echo "DEBUG Python 3 found: $(python3 --version)"

# CUDA check
if ! command -v nvcc &> /dev/null; then
    echo "❌ CUDA not found. Please install CUDA Toolkit"
    echo "   Download from: https://developer.nvidia.com/cuda-downloads"
    exit 1
fi

echo "✅ CUDA found: $(nvcc --version | head -n 1)"

echo ""
echo "Creating Python virtual environment..."
python3 -m venv venv

source venv/bin/activate


echo "Upgrading pip..."
pip install --upgrade pip

echo ""
echo "Installing Python dependencies..."
pip install -r requirements.txt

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