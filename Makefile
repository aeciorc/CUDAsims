NVCC = nvcc
PYTHON = python3
TARGET = monte_carlo.so
SOURCE = monte_carlo.cu
NVCC_FLAGS = -shared -fPIC -arch=sm_70 -O3

.PHONY: all clean run test

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) $(NVCC_FLAGS) -o $(TARGET) $(SOURCE)

run: $(TARGET)
	$(PYTHON) monte_carlo_viz.py

test: $(TARGET)
	@echo "Running single asset test..."
	$(PYTHON) -c "from monte_carlo_viz import *; sim = MonteCarloSimulator(10000); \
	             results = sim.simulate_single_asset(100, 0.07, 0.15, 1.0, 252); \
	             stats = sim.get_statistics(results, 90); \
	             print('Test passed! Mean:', stats['mean'])"

clean:
	rm -f $(TARGET) *.png

help:
	@echo "Available targets:"
	@echo "  make         - Compile the CUDA code"
	@echo "  make run     - Compile and run the visualization"
	@echo "  make test    - Run a quick test"
	@echo "  make clean   - Remove compiled files and images"
	@echo "  make help    - Show this help message"