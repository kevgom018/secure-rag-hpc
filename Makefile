# Build targets
#   make cpu        CPU search program (macOS and Linux)
#   make gpu        GPU programs (needs nvcc; built on Kaggle)
#   make asan       CPU program with AddressSanitizer + UndefinedBehaviorSanitizer
#   make vecreport  compiler report showing which loops were vectorized
#   make clean

UNAME := $(shell uname -s)
BIN   := bin
OBJ   := build

# --- CPU compiler and flags ----------------------------------------------
ifeq ($(UNAME),Darwin)
  # Apple clang has no bundled OpenMP runtime; use Homebrew's libomp.
  CXX      := clang++
  LIBOMP   := $(shell brew --prefix libomp 2>/dev/null)
  OMPFLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP)/include
  OMPLIBS  := -L$(LIBOMP)/lib -lomp
  ARCH     := -mcpu=native
  NOVEC    := -fno-vectorize -fno-slp-vectorize
  VECREPORT := -Rpass=loop-vectorize -Rpass-missed=loop-vectorize
else
  CXX      := g++
  OMPFLAGS := -fopenmp
  OMPLIBS  := -fopenmp
  ARCH     := -march=native
  NOVEC    := -fno-tree-vectorize
  VECREPORT := -fopt-info-vec-optimized
endif

CXXFLAGS := -std=c++17 -O3 -Wall -Wextra $(ARCH)

CPU_OBJS := $(OBJ)/search_cpu.o $(OBJ)/cpu_c0.o $(OBJ)/cpu_omp.o
HEADERS  := src/common.h src/topk.h src/cpu_backends.h

# --- GPU -----------------------------------------------------------------
NVCC      := nvcc
NVCCFLAGS := -std=c++17 -O3 -arch=sm_75 -lineinfo

.PHONY: all cpu gpu asan vecreport clean

all: cpu

cpu: $(BIN)/search_cpu

gpu: $(BIN)/hello_gpu

$(BIN) $(OBJ):
	mkdir -p $@

$(BIN)/search_cpu: $(CPU_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(OMPLIBS)

# C0 gets no OpenMP and no auto-vectorization: the scalar sequential baseline.
$(OBJ)/cpu_c0.o: src/cpu_c0.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(NOVEC) -c $< -o $@

$(OBJ)/cpu_omp.o: src/cpu_omp.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

$(OBJ)/search_cpu.o: src/search_cpu.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

# Sanitizer build: same sources and flags, lower optimization, debug info.
$(BIN)/search_cpu_asan: src/search_cpu.cpp src/cpu_c0.cpp src/cpu_omp.cpp $(HEADERS) | $(BIN)
	$(CXX) -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
	  $(OMPFLAGS) src/search_cpu.cpp src/cpu_c0.cpp src/cpu_omp.cpp -o $@ $(OMPLIBS)

asan: $(BIN)/search_cpu_asan

vecreport:
	@echo "== C0 (expect no vectorized loops) =="
	@$(CXX) $(CXXFLAGS) $(NOVEC) $(VECREPORT) -c src/cpu_c0.cpp -o /dev/null 2>&1 | grep -E "^src/cpu_c0.*remark" || echo "(no vectorization remarks)"
	@echo "== C1/C2 (expect the dot-product loop vectorized) =="
	@$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(VECREPORT) -c src/cpu_omp.cpp -o /dev/null 2>&1 | grep -E "^src/cpu_omp.*remark" || echo "(no vectorization remarks)"

$(BIN)/hello_gpu: src/hello_gpu.cu | $(BIN)
	$(NVCC) $(NVCCFLAGS) $< -o $@

clean:
	rm -rf $(BIN) $(OBJ)
