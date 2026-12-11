# Build targets
#   make cpu        CPU search program and the security demo's preprocessing program (macOS and Linux)
#   make gpu        GPU programs (needs nvcc; built on Kaggle)
#   make lib        bin/libsearch.so for the MPI script (GPU backends included when nvcc exists)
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

# -fPIC so the same objects can also go into the shared library.
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra -fPIC $(ARCH)

CORE_OBJS := $(OBJ)/cpu_search.o $(OBJ)/cpu_scalar.o $(OBJ)/cpu_omp.o
HEADERS   := src/common.h src/topk.h src/cpu_backends.h

# --- GPU -----------------------------------------------------------------
NVCC      := nvcc
NVCCFLAGS := -std=c++17 -O3 -arch=sm_75 -lineinfo
NVCCHOST  := -Xcompiler -fopenmp,-march=native,-fPIC
HAVE_NVCC := $(shell command -v $(NVCC) 2>/dev/null)

.PHONY: all cpu gpu lib asan vecreport clean

all: cpu

cpu: $(BIN)/search_cpu $(BIN)/preprocess

gpu: $(BIN)/hello_gpu $(BIN)/search_gpu

lib: $(BIN)/libsearch.so

$(BIN) $(OBJ):
	mkdir -p $@

$(BIN)/search_cpu: $(OBJ)/search_cpu.o $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(OMPLIBS)

# cpu-scalar gets no OpenMP and no auto-vectorization: the scalar sequential baseline.
$(OBJ)/cpu_scalar.o: src/cpu_scalar.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(NOVEC) -c $< -o $@

$(OBJ)/cpu_omp.o: src/cpu_omp.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

$(OBJ)/search_cpu.o: src/search_cpu.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -c $< -o $@

$(OBJ)/cpu_search.o: src/cpu_search.cpp $(HEADERS) | $(OBJ)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Security demo: text normalization, chunking and rule matching (OpenMP over documents).
$(BIN)/preprocess: security/preprocess.cpp src/common.h | $(BIN)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -Isrc $< -o $@ $(OMPLIBS)

# Sanitizer build: same sources and flags, lower optimization, debug info.
ASAN_SRCS := src/search_cpu.cpp src/cpu_search.cpp src/cpu_scalar.cpp src/cpu_omp.cpp
$(BIN)/search_cpu_asan: $(ASAN_SRCS) $(HEADERS) | $(BIN)
	$(CXX) -std=c++17 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined \
	  $(OMPFLAGS) $(ASAN_SRCS) -o $@ $(OMPLIBS)

asan: $(BIN)/search_cpu_asan

vecreport:
	@echo "== cpu-scalar (expect no vectorized loops) =="
	@$(CXX) $(CXXFLAGS) $(NOVEC) $(VECREPORT) -c src/cpu_scalar.cpp -o /dev/null 2>&1 | grep -E "^src/cpu_scalar.*remark" || echo "(no vectorization remarks)"
	@echo "== cpu-simd/cpu-openmp (expect the dot-product loop vectorized) =="
	@$(CXX) $(CXXFLAGS) $(OMPFLAGS) $(VECREPORT) -c src/cpu_omp.cpp -o /dev/null 2>&1 | grep -E "^src/cpu_omp.*remark" || echo "(no vectorization remarks)"

$(BIN)/hello_gpu: src/hello_gpu.cu | $(BIN)
	$(NVCC) $(NVCCFLAGS) $< -o $@

# The GPU code reuses the OpenMP top-K code from cpu_omp.o for host-side
# selection, so CPU and GPU backends select results with identical code.
$(OBJ)/gpu_backends.o: src/gpu_backends.cu src/gpu_backends.h $(HEADERS) | $(OBJ)
	$(NVCC) $(NVCCFLAGS) $(NVCCHOST) -c $< -o $@

$(BIN)/search_gpu: src/search_gpu.cu $(OBJ)/gpu_backends.o $(OBJ)/cpu_omp.o | $(BIN)
	$(NVCC) $(NVCCFLAGS) $(NVCCHOST) $< $(OBJ)/gpu_backends.o $(OBJ)/cpu_omp.o -o $@ -lgomp

ifneq ($(HAVE_NVCC),)
$(BIN)/libsearch.so: src/search_lib.cpp $(CORE_OBJS) $(OBJ)/gpu_backends.o | $(BIN)
	$(NVCC) $(NVCCFLAGS) $(NVCCHOST) -shared -DWITH_CUDA $< $(CORE_OBJS) $(OBJ)/gpu_backends.o -o $@ -lgomp
else
$(BIN)/libsearch.so: src/search_lib.cpp $(CORE_OBJS) | $(BIN)
	$(CXX) $(CXXFLAGS) $(OMPFLAGS) -shared $< $(CORE_OBJS) -o $@ $(OMPLIBS)
endif

clean:
	rm -rf $(BIN) $(OBJ)
