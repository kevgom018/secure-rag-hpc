# Secure RAG Pipeline: Parallel Retrieval and Attack Detection

## CIIC 5019 High-Performance Computing

Exact top-K cosine similarity search implemented sequentially, with OpenMP, with CUDA and with MPI4Py, plus a prompt-injection filter for retrieved documents. See [docs/plan.md](docs/plan.md) for the full design.

## Setup

### macOS (development, CPU only)

```bash
brew install libomp open-mpi
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
make cpu lib
```

### Linux / Kaggle (CPU and GPU)

```bash
pip install -r requirements.txt openmpi   # openmpi: MPI runtime, if the machine has none
make cpu gpu lib
```

## Quick check

```bash
python scripts/make_data.py --n 100000 --d 384 --b 64 --out data/smoke
bin/search_cpu --backend cpu-openmp --corpus data/smoke/corpus.bin --queries data/smoke/queries.bin --n 100000 --d 384 --b 64
python scripts/verify.py # checks every built version against a NumPy reference
mpiexec -n 2 python scripts/mpi_search.py --backend cpu-openmp --corpus data/smoke/corpus.bin --queries data/smoke/queries.bin --n 100000 --d 384 --b 64
bin/hello_gpu            # GPU machines only
scripts/env_info.sh      # records hardware and toolchain to results/env/
```

## Layout

```text
src/        C++ and CUDA sources
scripts/    data generation, verification, experiments, plotting
security/   document generation, embedding, detector, demo
results/    CSV results and environment records
figures/    generated plots
docs/       project plan and course material
report/     final paper
```
