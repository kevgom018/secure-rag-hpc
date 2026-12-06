# Build targets
#   make cpu      CPU search program (macOS and Linux)
#   make gpu      GPU programs (needs nvcc; built on Kaggle)
#   make clean

UNAME := $(shell uname -s)
BIN   := bin

# --- CPU compiler and OpenMP flags --------------------------------------
ifeq ($(UNAME),Darwin)
  # Apple clang has no bundled OpenMP runtime; use Homebrew's libomp.
  CXX      := clang++
  LIBOMP   := $(shell brew --prefix libomp 2>/dev/null)
  OMPFLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP)/include
  OMPLIBS  := -L$(LIBOMP)/lib -lomp
  # Flags that turn auto-vectorization off (used for the C0 baseline in M1).
  NOVEC    := -fno-vectorize -fno-slp-vectorize
else
  CXX      := g++
  OMPFLAGS := -fopenmp
  OMPLIBS  := -fopenmp
  NOVEC    := -fno-tree-vectorize
endif

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra

# --- GPU -----------------------------------------------------------------
NVCC      := nvcc
NVCCFLAGS := -std=c++17 -O3 -arch=sm_75 -lineinfo

.PHONY: all cpu gpu clean

all: cpu

cpu: $(BIN)/search_cpu

gpu: $(BIN)/hello_gpu

$(BIN):
	mkdir -p $(BIN)

$(BIN)/search_cpu: src/search_cpu.cpp src/common.h | $(BIN)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) $< -o $@ $(OMPLIBS)

$(BIN)/hello_gpu: src/hello_gpu.cu | $(BIN)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BIN)
