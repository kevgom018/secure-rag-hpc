# Secure RAG Pipeline: Parallel Retrieval and Attack Detection

## CIIC 5019 High-Performance Computing

Exact top-K cosine similarity search implemented sequentially, with OpenMP, with CUDA and with MPI4Py, plus a prompt-injection filter for retrieved documents. See [docs/plan.md](docs/plan.md) for the full design.

## Setup

### macOS (development, CPU only)

```bash
brew install libomp open-mpi
python3.11 -m venv .venv
source .venv/bin/activate   # repeat in each new terminal
pip install -r requirements.txt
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

## Experiments

```bash
python scripts/verify.py                                          # must pass first
python scripts/run_experiments.py --out results/NAME --data DIR   # E2-E8 with a GPU, E6-E8 without
python scripts/plot.py --kaggle results/kaggle1 --repeat results/kaggle2 --mac results/mac
```

`DIR` holds the generated vectors (about 6 GB, 10 GB on a 10-core CPU). The Kaggle runs use the M4 cell of [kaggle/run.ipynb](kaggle/run.ipynb). To test the whole pipeline in about a minute, add `--quick` to both scripts (corpus sizes divided by 100) and use a separate results folder.

## Security demo

```bash
python security/make_docs.py                        # regenerates docs.tsv, exemplars.txt, queries.txt (already committed)
python security/demo.py --out results/NAME          # development documents
python security/demo.py --out results/NAME --split test   # test documents (evaluate once, after the detector is final)
```

Needs `make cpu lib` first. The demo chunks the documents with `bin/preprocess`, embeds them with all-MiniLM-L6-v2, scores them with a pretrained prompt-injection classifier (both downloaded on first use), runs the detector and writes `security.md` plus timing CSVs. Add `--no-timing` to evaluate only. The Kaggle run uses the M5 cell of [kaggle/run.ipynb](kaggle/run.ipynb).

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

Note: Various parts of this project were facilitated/enhanced by AI, specifically Anthropic's Claude Opus model. This was mainly used to write, optimize, and debug code, as well as improve documentation and the report, and at times to interpret data and results.
