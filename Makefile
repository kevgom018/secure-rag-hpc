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

CPU_OBJS := $(OBJ)/search_cpu.o $(OBJ)/cpu_scalar.o $(OBJ)/cpu_omp.o
HEADERS  := src/common.h src/topk.h src/cpu_backends.h

# --- GPU -----------------------------------------------------------------
NVCC      := nvcc
NVCCFLAGS := -std=c++17 -O3 -arch=sm_75 -lineinfo

.PHONY: all cpu gpu asan vecreport clean

all: cpu

cpu: $(BIN)/search_cpu

gpu: $(BIN)/hello_gpu $(BIN)/search_gpu

$(BIN) $(OBJ):
	mkdir -p $@

$(BIN)/search_cpu: $(CPU_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(OMPLIBS)

# cpu-scalar gets no OpenMP and no auto-vectorization: the scalar sequential baseline.
$(OBJ)/cpu_scalar.o: src/cpu_scalar.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(NOVEC) -c $< -o $@

$(OBJ)/cpu_omp.o: src/cpu_omp.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

$(OBJ)/search_cpu.o: src/search_cpu.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

# Sanitizer build: same sources and flags, lower optimization, debug info.
$(BIN)/search_cpu_asan: src/search_cpu.cpp src/cpu_scalar.cpp src/cpu_omp.cpp $(HEADERS) | $(BIN)
	$(CXX) -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
	  $(OMPFLAGS) src/search_cpu.cpp src/cpu_scalar.cpp src/cpu_omp.cpp -o $@ $(OMPLIBS)

asan: $(BIN)/search_cpu_asan

vecreport:
	@echo "== cpu-scalar (expect no vectorized loops) =="
	@$(CXX) $(CXXFLAGS) $(NOVEC) $(VECREPORT) -c src/cpu_scalar.cpp -o /dev/null 2>&1 | grep -E "^src/cpu_scalar.*remark" || echo "(no vectorization remarks)"
	@echo "== cpu-simd/cpu-openmp (expect the dot-product loop vectorized) =="
	@$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(VECREPORT) -c src/cpu_omp.cpp -o /dev/null 2>&1 | grep -E "^src/cpu_omp.*remark" || echo "(no vectorization remarks)"

$(BIN)/hello_gpu: src/hello_gpu.cu | $(BIN)
	$(NVCC) $(NVCCFLAGS) $< -o $@

# The GPU program reuses the OpenMP top-K code from cpu_omp.o for host-side
# selection, so CPU and GPU backends select results with identical code.
$(BIN)/search_gpu: src/search_gpu.cu $(OBJ)/cpu_omp.o $(HEADERS) | $(BIN)
	$(NVCC) $(NVCCFLAGS) -Xcompiler -fopenmp,-march=native src/search_gpu.cu $(OBJ)/cpu_omp.o -o $@ -lgomp

clean:
	rm -rf $(BIN) $(OBJ)
