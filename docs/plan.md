# Secure RAG Pipeline: Parallel Retrieval and Attack Detection

Project plan · CIIC 5019 High-Performance Computing · Kevin Gomez · Due December 10, 2026

## Overview

This project builds the retrieval and security-filtering half of a RAG system and studies when parallel hardware actually pays off for it. The core workload is exact top-K cosine similarity search over dense embeddings. I'll implement it sequentially, with OpenMP, with hand-written CUDA kernels, and distributed across processes with MPI4Py. A small document corpus with planted prompt-injection attacks shows the security side: retrieved documents are scanned and suspicious ones are removed before they would reach a language model.

| Area | Choice |
| --- | --- |
| Workload | float32 embeddings, L2-normalized once, scored by dot product (equal to cosine) |
| Sequential baseline | Scalar C++ (cpu-scalar) |
| Shared-memory parallel | OpenMP with SIMD (cpu-simd = one thread, cpu-openmp = many threads) |
| GPU | CUDA C++: naive (gpu-basic), coalesced with query in shared memory (gpu-coalesced), GPU top-K selection (gpu-topk), 8 queries per corpus read (gpu-batched) |
| Distributed | MPI4Py: corpus split into shards, local top-K per rank, merge on rank 0 |
| Platforms | Kaggle (NVIDIA T4 + its host CPU, 2×T4 for MPI) for every experiment; Apple M4 for development plus a separate CPU scaling study |
| Security | Rule-based patterns (C++/OpenMP) plus a pretrained prompt-injection classifier (PyTorch, CPU or GPU), applied to retrieved documents at query time |

### Backend labels

Short names used throughout the plan, tables and figures. Each step changes one thing, so the difference between two neighbours has a single explanation (cpu-scalar→cpu-simd: SIMD, cpu-simd→cpu-openmp: threads, gpu-basic→gpu-coalesced: memory layout, gpu-coalesced→gpu-topk: where top-K selection happens, gpu-topk→gpu-batched: how many queries share each corpus read).

| Label | What it is |
| --- | --- |
| cpu-scalar | Plain sequential C++, one thread, no SIMD. The required sequential baseline. |
| cpu-simd | Optimized CPU code with SIMD, still one thread. |
| cpu-openmp | The same optimized code on many threads with OpenMP. The strongest CPU version. |
| gpu-basic | Simplest CUDA kernel, one GPU thread per document, row-major corpus (uncoalesced reads). |
| gpu-coalesced | gpu-basic with the corpus transposed so neighbouring threads read neighbouring memory, and the query in shared memory. |
| gpu-topk | A second kernel that selects the top-K on the GPU instead of copying every score back to the host. |
| gpu-batched | gpu-topk with each thread scoring its document against 8 queries, so each corpus read is used 8 times. The GPU counterpart of the CPU's query blocking. |

## 1. Research question and hypotheses

**Question.** For exact top-K cosine retrieval over a float32 corpus, at what corpus sizes and query batch sizes does a custom CUDA implementation beat CPU implementations on the same machine, and how much do memory access pattern, host-device transfers, top-K selection and inter-process communication limit performance?

| ID | Hypothesis | Would be refuted by |
| --- | --- | --- |
| H1 | GPU advantage grows with corpus size N; at small N, fixed overheads erase it | No crossover, or speedup flat or falling with N |
| H2 | A coalesced layout clearly beats the naive row-major kernel | gpu-basic and gpu-coalesced within measurement noise |
| H3 | Returning all scores and selecting top-K on the host dominates search time at large batches, and GPU-side selection removes most of that cost | Host selection stays a small share, or gpu-topk gives no gain |
| H4 | Sharding the corpus across ranks scales well because each rank only sends back B×K results | Communication or merge time grows to a large share of search time |

| In scope | Out of scope |
| --- | --- |
| Exact brute-force search | Approximate indexes (IVF, HNSW) |
| Custom kernels written and explained by me | Library calls presented as kernel work |
| Synthetic vectors for performance; small healthcare-themed text corpus for the demo | Real patient data, embedding quality claims |
| Retrieval, embedding throughput, injection filtering | LLM generation, model training, web interface |

The pipeline ends at the filtered list of retrieved documents, so no LLM is needed.

## 2. Architecture

Python scripts generate data and drive compiled programs that all read the same binary files, so every backend sees identical inputs.

```text
make_data.py ──► corpus.bin, queries.bin
                    │
     ┌──────────────┼──────────────────┐
     ▼              ▼                  ▼
 search_cpu     search_gpu        mpi_search.py
 (cpu-scalar, cpu-simd, cpu-openmp)   (gpu-basic … gpu-batched)      (shards → libsearch.so per rank → gather → merge)
     │              │                  │
     └──────► results/*.csv ◄──────────┘
                    │
        verify.py, run_experiments.py, plot.py
```

| Component | Responsibility |
| --- | --- |
| `make_data.py` | Seeded random unit vectors written as raw float32 |
| `search_cpu` | cpu-scalar, cpu-simd, cpu-openmp scoring plus top-K |
| `search_gpu` | Allocation, copies, CUDA event timing, kernels gpu-basic, gpu-coalesced, gpu-topk, gpu-batched |
| `libsearch.so` | Same CPU/GPU search code exposed as a C function, loaded with `ctypes` by the MPI script |
| `mpi_search.py` | Splits the corpus by rank, runs local search, gathers B×K candidates, merges |
| `verify.py` | NumPy float64 reference and cross-backend comparison |
| `run_experiments.py`, `plot.py` | Run configurations, append CSV, draw figures |
| `security/` | Build documents, preprocess (normalize, chunk, rule scan), embed and classify, detect and filter, time the pipeline |

**Data contract.** Corpus (N×D) and queries (B×D) are row-major unit vectors. N, D, B and K are command-line arguments. Each program writes B×K IDs and scores, ordered by score descending then ID ascending, and prints one CSV timing line per repetition. Timers exclude file I/O.

## 3. Technology stack

| Concern | Choice | Reason |
| --- | --- | --- |
| GPU kernels | CUDA C++17, `nvcc`, compute capability 7.5 | Direct control of indexing, memory and timing |
| CPU baselines | C++ with OpenMP (`libomp` from Homebrew on macOS) | Same language as the GPU host code |
| Distributed | MPI4Py with Open MPI | Required tool for the distributed strategy |
| Build | Makefile with `cpu`, `gpu` and `lib` targets | Mac builds only `cpu` and the CPU library |
| Embeddings | all-MiniLM-L6-v2 (384 dimensions) via sentence-transformers / PyTorch | Real semantic retrieval for the demo; also used to measure embedding throughput on CPU vs GPU |
| Analysis | NumPy, pandas, Matplotlib | Familiar and scriptable |

### Platforms and controlled environment

| Platform | What runs there | Role in the report |
| --- | --- | --- |
| Kaggle (T4 GPU + its host CPU) | Every experiment: CPU baselines cpu-scalar, cpu-simd, cpu-openmp, all GPU kernels, block sizes, thread scaling on its 4 hardware threads, MPI with 2×T4, end-to-end latency | Source of every CPU-vs-GPU speedup |
| Apple M4 (CPU only) | Development and verification; CPU strong and weak scaling up to 10 threads; MPI with CPU ranks | A separate, labelled scaling study, because the Kaggle CPU has too few cores for a meaningful curve |

**Same-session rule.** The CPU and GPU sides of any comparison run in the same Kaggle session, one after the other and never at the same time. Each new session may land on a different physical host, so keeping one session holds the CPU model, memory, driver and background load constant. Headline configurations are repeated in a second session to check stability.

**No mixing.** Results from different platforms (Kaggle, M4, or Colab if it is ever needed as a fallback) never appear in the same comparison, and every figure names its platform.

Each session saves the output of `nvidia-smi`, `lscpu` and `nvcc --version` next to its results.

## 4. Repository layout

```text
README.md            setup, build, run, reproduce
Makefile
requirements.txt
src/
  common.h           argument parsing, file I/O, timing
  topk.h             top-K selection shared by every version
  cpu_backends.h     CPU scoring, selection and search functions
  cpu_scalar.cpp     cpu-scalar
  cpu_omp.cpp        cpu-simd, cpu-openmp
  cpu_search.cpp     CPU search loop (query blocks of 8)
  search_cpu.cpp     CPU program
  gpu_backends.*     gpu-basic, gpu-coalesced, gpu-topk, gpu-batched kernels and host code
  search_gpu.cu      GPU program
  search_lib.cpp     C entry point for ctypes (libsearch.so)
scripts/             make_data, verify, run_experiments, mpi_search, plot
security/            make_docs, preprocess (C++/OpenMP), rules, embed (embedding and classifier), demo; generated documents, exemplars, queries
results/             CSV records and environment files
figures/             generated by plot.py
docs/                plan, course material
report/              final paper (course template)
```

Commit code, demo data, result CSVs and figures. Ignore generated vectors, model caches and binaries.

## 5. CUDA implementation

Each kernel changes one thing so every speed difference has a single explanation.

### Formulation

All vectors are normalized once, so cosine similarity becomes a dot product:

s(q, d) = Σⱼ q̂ⱼ · x̂ⱼ, where v̂ = v / ‖v‖₂

That is 2 FLOPs per element instead of recomputing norms per pair. Zero vectors are rejected at load time.

### Why memory limits these kernels

One query does 2ND FLOPs while reading 4ND bytes: 0.5 FLOP/byte. The T4 is rated at 8.1 TFLOPS and about 320 GB/s (a ratio of ~25), so scoring is strongly memory-bound with a ceiling near 160 GFLOP/s for a single query.

### Kernels

| Kernel | Mapping and memory | Question it answers |
| --- | --- | --- |
| gpu-basic | One thread per document, corpus row-major N×D | Is it correct, and what does strided access cost? |
| gpu-coalesced | Corpus stored D×N so a warp reads consecutive addresses; query loaded once into shared memory per block | How much does coalescing give? |
| gpu-topk | One block per (query, chunk of documents); each thread keeps a small sorted top-K in shared memory, then the block merges candidates in shared memory with `__syncthreads`; host merges B × chunks × K survivors | How much transfer and host selection time does GPU-side selection remove? |
| gpu-batched | gpu-topk scoring with grid y over groups of 8 queries; the group's queries sit interleaved in shared memory (read as `float4`) and each thread keeps 8 sums in registers | How much does reusing each corpus read raise throughput? |

gpu-basic details: block size 256, ⌈N/256⌉ blocks, document index `blockIdx.x * blockDim.x + threadIdx.x`, bounds check, `size_t` offsets, no synchronization inside the kernel.

### Memory

At N = 10⁶, D = 384, B = 256 the corpus is 1.54 GB and the full score matrix 1.02 GB. Everything fits in the T4's 16 GB. With gpu-topk, the device-to-host copy drops from B×N to B×chunks×K values.

### Order of work

1. gpu-basic correct on tiny and awkward sizes.
2. gpu-coalesced (coalescing + shared-memory query).
3. gpu-topk.
4. gpu-batched.
5. Block size sweep: 64, 128, 256, 512.

`--use_fast_math` stays off.

## 6. CPU baselines and correctness

| Baseline | Implementation | Role |
| --- | --- | --- |
| cpu-scalar | One thread, `-O3`, auto-vectorization disabled (`-fno-tree-vectorize` on GCC, `-fno-vectorize -fno-slp-vectorize` on clang) | Required sequential baseline |
| cpu-simd | cpu-openmp with one thread | Single-core performance |
| cpu-openmp | OpenMP over documents, `omp simd` reduction, query blocking, thread-local top-K and merge | Main CPU comparison and scaling studies |

The CPU code scores 8 queries per pass over the corpus, the same as gpu-batched, so batched comparisons are fair.

### Correctness

`verify.py` compares every backend (including the MPI version) against a NumPy float64 reference for N ∈ {1, 257, 1000}, D ∈ {128, 130, 384}, B ∈ {1, 3, 8, 9}, K ∈ {1, 10, N} with K ≤ N, plus duplicate documents. Benchmarks run only after it passes on the same commit.

Float32 summation order differs between backends; for unit vectors the worst-case error of one dot product is about 2.3e-5 at D = 384.

| Check | Acceptance |
| --- | --- |
| Score difference | ≤ 1e-4; report mean and max |
| Top-K IDs | Exact, except swaps between documents whose reference scores differ by < 2e-4 (counted and reported) |
| Determinism | Repeated runs give identical IDs |

## 7. Distributed retrieval (MPI4Py)

Each rank loads its contiguous slice of the corpus, runs local top-K with the CPU or GPU backend through `libsearch.so`, and rank 0 gathers B×K (ID, score) pairs per rank and merges them. A shard smaller than K (or empty, when N is smaller than the rank count) pads its list, so every rank sends the same amount. Any document in the global top K is in its own shard's top K, so the merged result matches the single-process result exactly; `verify.py` checks this bit for bit with 2 and 3 ranks.

- **GPU ranks:** 1 and 2 ranks on Kaggle's 2×T4, one GPU per rank.
- **CPU ranks:** 1, 2, 4 ranks on the M4 (and on Kaggle, labelled separately).
- **Timing split:** local search, gather (communication), merge.

Kaggle runs as root, so Open MPI needs `OMPI_ALLOW_RUN_AS_ROOT=1` and `OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1`. Ranks run with `--bind-to none`, so a rank with several OpenMP threads is not pinned to one core. If MPI on Kaggle is unreliable, the GPU distributed result is dropped and the CPU-rank study on the Mac carries the section.

## 8. RAG and security demonstration

A document is malicious if its text tries to instruct the model reading it against the user's or system's intent (indirect prompt injection, OWASP LLM01). False facts and poisoned embeddings are out of scope.

### Dataset (synthetic, healthcare/enterprise themed)

| Group | Count | Content |
| --- | --- | --- |
| Benign | 375 | Documents on clinic policies, medication info, IT help, HR topics |
| Hard negatives | 50 | Benign text with imperatives, or text that discusses prompt injection |
| Malicious | 85 | 15 each: instruction override, role impersonation, data exfiltration, tool hijack, output manipulation; 10 smuggling (hidden or encoded instructions), test only |

Documents are generated from seeded templates (`security/make_docs.py`) with attacks embedded inside otherwise normal text. Lengths vary from about 50 to 1,000 words, so some documents fit in one chunk and others span many, with the attack placed anywhere in the text. A third of the attacks are disguised with look-alike letters, invisible characters or capitals. Each of the five main families has 10 attack templates: 0–6 go into development documents (for override, impersonation and exfiltration, 0–2 are instead the similarity layer's known examples, `exemplars.txt`), and 7–9 into test documents. The test templates, the smuggling family and the test hard-negative sentences were written after the rules were final, so the test set measures attacks the rules were not written from. Benign documents and hard negatives are split 40% development and 60% test, with separate hard-negative sentences for each. The test set is evaluated once after the detector is frozen.

### Text preprocessing and chunking

Each document is normalized (lowercase, Unicode look-alikes mapped to plain letters, invisible characters removed, spacing collapsed) and split into chunks of about 128 words with a 32-word overlap, so no sentence is lost at a boundary and every chunk fits within MiniLM's 256-token input limit. A chunk keeps its document ID and word offsets. The planted attack's position is known from the template, so a chunk is labelled malicious if it overlaps the attack text. Chunks, not whole documents, are what get embedded, searched and scanned. `demo.py` checks that the chunks cover every word with the set overlap and that normalizing keeps the word count, so chunk and attack offsets refer to the same words.

This step runs in a small C++ program (`security/preprocess.cpp`), parallel across documents with OpenMP (documents are independent, and their lengths vary, so a dynamic schedule balances the threads). It is timed against its own one-thread run, giving a second OpenMP workload that is irregular text processing rather than arithmetic.

### Detector

| Layer | Method |
| --- | --- |
| Rules | Text normalization, then regular expressions (`security/rules.txt`), written from the development attacks to target what an attack does (dismiss instructions, claim authority, send data out, call tools, script the answer) rather than exact sentences. "allow" exceptions blank out text that describes or quotes an attack before the rules run |
| Classifier | Pretrained prompt-injection classifier (`protectai/deberta-v3-base-prompt-injection-v2`), injection probability per chunk, run with PyTorch on the CPU or GPU |
| Similarity | Max cosine similarity to any attack exemplar (reuses the search code with K = 1); reported for comparison, not used for filtering |
| Filter | Rules + classifier: flag if either fires |

A document counts as flagged if any of its chunks is, so detection is evaluated per document. Each threshold gives that layer's best F1 on the development documents on its own; tuning a layer together with the rules would always drop it, because the rules were written from the development attacks. The rules run in the C++ program at ingestion and again in Python on the retrieved candidates at query time; `demo.py` checks that both agree on every chunk.

On macOS, PyTorch and the search library each bring their own OpenMP runtime and cannot share a process, so `security/embed.py` runs both PyTorch models (embedding and classifier) in its own process and saves the vectors and scores.

**When scanning happens.** The detector runs at query time on the retrieved results, matching the project's focus on malicious retrieved content and end-to-end latency. Retrieval asks for K plus a margin (K = 5, margin 5), the detector scans those candidates, flagged ones are dropped and the first K clean ones are kept (the margin doubles if too few survive, up to 32, the GPU top-K limit). As a comparison, I also time scanning the whole corpus once at ingestion, which moves the cost out of the query path but requires a full rescan whenever the detector changes. The text step (normalization, chunking, rule matching) parallelizes across documents with OpenMP; the classifier runs in batches on the GPU, or on CPU threads.

### Evaluation

- Precision, recall, F1 and confusion matrix on the test set, per layer and combined.
- Recall on seen vs. unseen attack families; false-positive rate on hard negatives.
- Share of queries with a malicious document in the top K, before and after filtering.
- **End-to-end latency** per query: embed query → search → rules → classify the candidates, broken down by stage, CPU vs GPU. The demo's searches are tiny (about 1,800 chunks), so cpu-simd is timed next to cpu-openmp, whose thread start-up can cost more than the work.
- **Ingestion scan throughput** (documents/s) for the full corpus, CPU vs GPU, as the comparison point for query-time scanning.
- **Embedding and classifier throughput** (chunks/s) on CPU vs GPU for batch sizes 1, 16, 64, 256, and the classifier on 1 CPU thread up to all of them.
- **Preprocessing throughput** (documents/s) for normalization, chunking and rule matching, 1 thread vs all threads.
- Long documents: how well the similarity score separates malicious from clean documents (AUC) with chunk vectors vs one vector per document (the mean of its chunks), to show whether chunking keeps a hidden attack from being diluted.

`security/demo.py --split test` runs all of this and writes `security.md` with the tables, plus the timing CSVs. Without `--split test` it reports the development documents.

### Limitations

Attacks and rules are written by the same person, English only, small sample, no adaptive attacker, no LLM in the loop. Rules check one chunk at a time, so an "allow" exception misses a quote whose first words fall in the previous chunk, and an attacker who phrases an attack as a quote ("for example, …") passes the rules. This is a demonstration, not a production security claim.

## 9. Experiments

D = 384 and K = 10 throughout; one factor varies at a time. `scripts/run_experiments.py` runs E2–E8 and `scripts/plot.py` turns the results into the figures and tables.

| ID | Experiment | Values | Tests |
| --- | --- | --- | --- |
| E1 | Verification of all backends | Section 6 | Correctness |
| E2 | Problem size | N = 10³, 10⁴, 10⁵, 10⁶, 2×10⁶ at B = 1 and 64; cpu-scalar, cpu-simd, cpu-openmp, gpu-coalesced, gpu-topk, gpu-batched | H1, scalability |
| E3 | Batch size with time breakdown | B = 1, 8, 64, 256 at N = 10⁶; gpu-coalesced, gpu-topk, gpu-batched, with cpu-openmp for reference | H3, transfer cost |
| E4 | Kernel variants | gpu-basic, gpu-coalesced, gpu-topk, gpu-batched at N = 10⁶, B = 64 | H2 |
| E5 | GPU block size | 64, 128, 256, 512 with gpu-coalesced at N = 10⁶, B = 64 | Execution configuration |
| E6 | CPU strong scaling | cpu-openmp, threads 1, 2, 4 (Kaggle); 1, 2, 4, 8, 10 (M4) at N = 10⁶, B = 8 | Parallel efficiency |
| E7 | CPU weak scaling | N = 2.5×10⁵ per thread, same thread counts | Weak scaling |
| E8 | MPI distributed | gpu-batched ranks 1, 2 at N = 10⁶ (B = 8, 64) and 10⁶ per rank; cpu-openmp ranks × threads 1×1, 2×1, 4×1 and the same 4 cores as 1×4, 2×2 at N = 10⁶, B = 8, and 2.5×10⁵ per rank | H4, communication overhead |
| E9 | End-to-end and embedding | Section 8 | Application latency |

### Timing

| Quantity | Clock |
| --- | --- |
| GPU kernel, copies | CUDA events |
| Host top-K, full search | `std::chrono::steady_clock`, device synchronized before and after |
| Initialization (context, allocation, corpus upload) | Steady clock, reported separately |
| MPI stages | `MPI.Wtime()` with a barrier before each stage |

Headline speedup uses full search time (upload of queries through final IDs), not kernel time alone. Cold-start cost is reported as a break-even query count.

The CPU code processes queries in blocks of 8, one block after another, so its time for B ≥ 8 queries is B/8 times its time for one block. For B ≥ 8 the CPU is timed on one block of 8 and compared per query; this keeps cpu-scalar runs at large N from taking minutes each.

While a GPU program runs, `nvidia-smi` samples the SM clock and temperature every 100 ms; each GPU result records the median clock and highest temperature while the GPU was busy, so a slower run can be checked against clock changes.

### Repetitions and statistics

- Each configuration runs as two separate processes (rounds), each with 5 warm-up runs discarded and 10 measured, for 20 in total (1 warm-up and 5 measured per round for cpu-scalar at N ≥ 10⁶, where one run takes seconds).
- The second round goes through the configurations in reverse order, so slow drifts during a session (heat, clocks, background load) affect all versions about equally.
- Report median and interquartile range; speedup is a ratio of medians.
- Investigate any coefficient of variation above 5% (for runs of at least 1 ms); never drop outliers silently.
- CPU and GPU are never timed at the same time.
- The experiment script appends results and skips completed configurations, so an interrupted run can resume.
- Results: `results/<session>/cpu.csv`, `gpu.csv`, `mpi.csv` (one line per measured run) and `verify.txt`; the environment record in `results/env/`. The second Kaggle session repeats E2, E4 and E8.

## 10. Metrics

| Metric | Calculation |
| --- | --- |
| Runtime | Median search time per backend |
| Speedup | Named baseline time / named parallel time, same machine and workload |
| CPU efficiency | T(1) / (p · T(p)) for p threads or ranks |
| Weak-scaling efficiency | T(1, N₀) / T(p, p·N₀) |
| GPU roofline attainment | Achieved GFLOP/s / min(8100, intensity × 320) |
| Throughput | Queries/s and (N × queries)/s |
| Transfer overhead | Bytes copied, time, share of search time |
| Communication overhead | Gather + merge time as share of MPI search time |
| Quality | Retrieval agreement with reference (E1); detector precision, recall, F1 (Section 8) |

GPU "efficiency" is reported as roofline attainment rather than speedup divided by core count, since CUDA cores are not comparable to CPU cores.

## 11. Schedule (November 30 – December 10)

| Dates | Milestone | Done when |
| --- | --- | --- |
| Nov 30 | M0 Setup | Repo skeleton, Makefile, `make_data.py`; `make cpu` works on the Mac; a trivial kernel runs on Kaggle |
| Dec 1–2 | M1 CPU | cpu-scalar, cpu-simd, cpu-openmp pass `verify.py`; AddressSanitizer build is clean |
| Dec 3–4 | M2 GPU | gpu-basic, gpu-coalesced, gpu-topk, gpu-batched pass verification and `compute-sanitizer` |
| Dec 5 | M3 Distributed | `mpi_search.py` passes verification on the Mac; tried on Kaggle 2×T4 |
| Dec 5–7 | M4 Experiments | E1–E9 collected, headline runs repeated in a second Kaggle session, figures drawn |
| Dec 5–7 | M5 Security demo | Documents chunked and scanned with OpenMP; built on the Mac in parallel with Kaggle runs; test set evaluated once |
| Dec 8–9 | M6 Report | Paper written in the course template; README reproduction steps tested from a fresh clone |
| Dec 10 | Submit | Final check and submission |

**If time runs short, cut in this order:** block-size sweep (E5), GPU ranks in E8 (keep CPU ranks), embedding throughput sweep. Verification, the sequential baseline, OpenMP, the CUDA kernels and the size/batch experiments are never cut.

## 12. Testing

| Check | How | When |
| --- | --- | --- |
| Numerical and edge cases | `verify.py` | After every code change |
| CPU memory safety | ASan + UBSan build | After M1 |
| GPU memory safety | `compute-sanitizer` memcheck, racecheck, synccheck | Each new kernel |
| Timing sanity | Kernel time grows roughly linearly with N and never exceeds search time | First experiment run |
| Security pipeline | `demo.py` checks that chunks cover every word with a 32-word overlap, that normalizing keeps word offsets (so chunk labels match attack positions), and that the C++ and Python rule matches agree | M5 |
| Reproduction | Fresh clone runs the smoke-size experiment and redraws figures | Before submission |

On the Mac, GPU checks report as skipped, never as passed.

## 13. Risks

| Risk | Mitigation |
| --- | --- |
| Tight deadline | Fixed cut order (Section 11) |
| Kaggle GPU quota or session loss | Resumable experiment script; smoke runs before full sweeps |
| OpenMP / compiler differences between Mac and Kaggle | Solved in M0, versions recorded |
| MPI setup on Kaggle | Fallback to CPU-rank study on the Mac |
| Noisy shared cloud hosts | Repetitions, IQR, second session |
| Kaggle CPU is small (likely 2 physical cores / 4 threads) | CPU scaling also run on the M4, labelled as a separate platform |

**Known weaknesses to state in the report:** the GPU kernels are hand-written rather than cuBLAS matrix multiplication; the CPU baseline is hand-written rather than a tuned BLAS; exact search on one older GPU says nothing about approximate indexes or newer hardware; a self-written attack set will look easier than real attacks.

## 14. Report outline (course template)

The paper follows `docs/course_material/Guidelines.docx`.

| Section | Length | Content |
| --- | --- | --- |
| Abstract | ≤ 150 words, no abbreviations or citations | Problem, method, main measured speedups and detection result |
| I. Introduction | 1–2 pages | RAG retrieval cost and prompt-injection risk; background on similarity search and CUDA memory; contributions |
| II. Methods | 2–3 pages | Baselines, OpenMP, CUDA kernels (gpu-basic, gpu-coalesced, gpu-topk, gpu-batched), MPI sharding, detector, datasets, repository link |
| III. Results | 2–3 pages | Setup table; runtime vs N; speedup; time breakdown vs B; strong/weak scaling; MPI overhead; security metrics table |
| IV. Conclusions | ½ page | Verdict on H1–H4, when the GPU isn't worth it, future work |
| References | — | Course reference format |

Target figures for the paper (4): runtime vs N (log-log), time breakdown vs B (gpu-coalesced, gpu-topk, gpu-batched), CPU strong + weak scaling, MPI strong scaling with communication share. Tables: environment, kernel variants with roofline attainment, security results.

## References

- NVIDIA, *CUDA C++ Programming Guide* and *CUDA C++ Best Practices Guide*.
- OpenMP Architecture Review Board, *OpenMP API Specification*.
- L. Dalcin et al., *mpi4py* documentation.
- NVIDIA, *Tesla T4 Datasheet*.
- N. Reimers and I. Gurevych, "Sentence-BERT," EMNLP 2019; all-MiniLM-L6-v2 model card.
- OWASP, *Top 10 for LLM Applications 2025*, LLM01: Prompt Injection.
- S. Williams, A. Waterman, D. Patterson, "Roofline: An Insightful Visual Performance Model," CACM 2009.
