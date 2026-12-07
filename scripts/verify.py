"""Check every search backend against a NumPy float64 reference.

Runs each available backend on a grid of small and awkward sizes, plus a
duplicate-document case and one larger case, and compares the returned
top-K IDs and scores with an exact float64 computation.

Acceptance (see docs/plan.md, section 6):
  * every returned score is within 1e-4 of the float64 score of that document
  * returned IDs match the reference exactly, except swaps between documents
    whose reference scores differ by less than 2e-4 (counted and reported)
  * no duplicate IDs, scores in non-increasing order
  * repeated runs give identical results; cpu-simd and cpu-openmp give identical results;
    gpu-topk and gpu-batched give the same results as gpu-coalesced (same sums,
    added in the same order); the MPI version gives the same results as the
    single-process version it runs on each shard

GPU backends are reported as SKIPPED when bin/search_gpu is not built, and
the MPI version when bin/libsearch.so, mpiexec or mpi4py is missing.
gpu-topk and gpu-batched support K <= 32, so cases with larger K skip them.

Usage:
    python scripts/verify.py [--save results/verification.csv]
"""

import argparse
import importlib.util
import itertools
import os
import shutil
import subprocess
import sys

import numpy as np

# Paths are built from this file's location, so the script works no matter
# which folder it is run from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from make_data import write_unit_vectors  # noqa: E402  (same generator as the experiments)

CPU_BIN = os.path.join(ROOT, "bin", "search_cpu")
GPU_BIN = os.path.join(ROOT, "bin", "search_gpu")
LIB = os.path.join(ROOT, "bin", "libsearch.so")
MPI_SCRIPT = os.path.join(ROOT, "scripts", "mpi_search.py")
WORK = os.path.join(ROOT, "data", "verify")  # temporary test data, deleted at the end

# Tolerances. A float32 dot product of unit vectors can be off by about
# 2.3e-5 at D = 384 just from rounding, so 1e-4 leaves a safe margin while
# still catching real bugs (a wrong index or a missing term is off by ~1e-2).
SCORE_TOL = 1e-4
# Two documents whose true scores are this close can legitimately come back
# in either order, because float32 rounding can flip them.
SWAP_TOL = 2e-4

# Test sizes. They include awkward values on purpose:
#   N = 1     a corpus with a single document
#   N = 257   one more than a GPU block of 256, so the last block is partial
#   D = 130   not a multiple of the SIMD width, so the loop has a leftover part
#   B = 9     one more than the query block of 8, so the last block is partial
GRID_N = [1, 257, 1000]
GRID_D = [128, 130, 384]
GRID_B = [1, 3, 8, 9]


TK_MAX_K = 32  # largest K the GPU top-K kernel supports


def backends():
    """List every backend to test as (label, program, extra arguments, max K).

    cpu-openmp runs with 3 threads (odd, so documents don't split evenly between
    threads) and 4 threads (even), to catch mistakes in how work is divided.
    gpu-coalesced also runs with blocks of 64 and 512 threads, so the shared-memory query
    load is tested with fewer and more threads than the query has elements.
    The MPI version runs with 2 and 3 ranks (3 splits unevenly, and small
    cases leave some ranks with no documents at all), one thread per rank.
    """
    cpu = [("cpu-scalar", CPU_BIN, ["--backend", "cpu-scalar"], None),
           ("cpu-simd", CPU_BIN, ["--backend", "cpu-simd"], None),
           ("cpu-openmp-t3", CPU_BIN, ["--backend", "cpu-openmp", "--threads", "3"], None),
           ("cpu-openmp-t4", CPU_BIN, ["--backend", "cpu-openmp", "--threads", "4"], None)]
    gpu = [("gpu-basic", GPU_BIN, ["--backend", "gpu-basic"], None),
           ("gpu-coalesced", GPU_BIN, ["--backend", "gpu-coalesced"], None),
           ("gpu-coalesced-b64", GPU_BIN, ["--backend", "gpu-coalesced", "--block", "64"], None),
           ("gpu-coalesced-b512", GPU_BIN, ["--backend", "gpu-coalesced", "--block", "512"], None),
           ("gpu-topk", GPU_BIN, ["--backend", "gpu-topk"], TK_MAX_K),
           ("gpu-batched", GPU_BIN, ["--backend", "gpu-batched"], TK_MAX_K)]

    def mpi(label, ranks, backend, max_k):
        # The program is mpiexec; the Python script and its options are arguments.
        return (label, "mpiexec", ["-n", str(ranks), "--oversubscribe", sys.executable,
                                   MPI_SCRIPT, "--backend", backend], max_k)
    mpi_cpu = [mpi("mpi-cpu-r2", 2, "cpu-openmp", None), mpi("mpi-cpu-r3", 3, "cpu-openmp", None)]
    mpi_gpu = [mpi("mpi-gpu-r2", 2, "gpu-batched", TK_MAX_K)]
    return cpu, gpu, mpi_cpu, mpi_gpu


def reference(corpus, queries, k):
    """Compute the correct answer in float64 (double precision).

    Returns the full B x N score matrix and, for each query, the IDs of the
    k best documents ordered by score descending, then ID ascending (the same
    tie rule the C++ code uses).
    """
    s = queries.astype(np.float64) @ corpus.astype(np.float64).T
    ids = np.arange(corpus.shape[0])
    top = np.empty((queries.shape[0], k), dtype=np.int64)
    for r in range(queries.shape[0]):
        # lexsort sorts by the last key first: highest score, then lowest ID.
        top[r] = np.lexsort((ids, -s[r]))[:k]
    return s, top


def run_backend(binary, extra, case_dir, n, d, b, k, tag):
    """Run one backend on one test case and read back its results.

    Uses a single repetition with no warm-up, since only the answers matter
    here, not the timing. Returns (ids, scores, None) on success or
    (None, None, error message) if the program failed.
    """
    ids_path = os.path.join(case_dir, f"ids_{tag}.bin")
    scores_path = os.path.join(case_dir, f"scores_{tag}.bin")
    cmd = [binary, *extra,
           "--corpus", os.path.join(case_dir, "corpus.bin"),
           "--queries", os.path.join(case_dir, "queries.bin"),
           "--n", str(n), "--d", str(d), "--b", str(b), "--k", str(k),
           "--warmup", "0", "--reps", "1",
           "--out-ids", ids_path, "--out-scores", scores_path]
    # stdin is closed because mpiexec forwards it, and it could be the caller's script.
    r = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True)
    if r.returncode != 0:
        return None, None, r.stderr.strip()
    ids = np.fromfile(ids_path, dtype=np.int32).reshape(b, k)
    scores = np.fromfile(scores_path, dtype=np.float32).reshape(b, k)
    return ids, scores, None


def check(ids, scores, ref_s, ref_top, n):
    """Compare one backend's answer with the reference.

    Returns (list of error messages, number of excused swaps, array of
    score errors). An empty error list means the answer is acceptable.
    """
    errors, excused = [], 0
    b, k = ids.shape
    if ids.min() < 0 or ids.max() >= n:
        return ["ID out of range"], 0, np.array([0.0])

    # 1. Scores: look up the true float64 score of every document the backend
    #    returned and compare it with the score the backend reported.
    true = np.take_along_axis(ref_s, ids.astype(np.int64), axis=1)
    err = np.abs(scores.astype(np.float64) - true)
    if err.max() > SCORE_TOL:
        errors.append(f"score error {err.max():.2e} > {SCORE_TOL}")

    for r in range(b):
        # 2. Each document may appear only once in a query's results.
        if len(set(ids[r].tolist())) != k:
            errors.append(f"query {r}: duplicate IDs")
        # 3. Results must be sorted from best to worst.
        if np.any(np.diff(scores[r]) > 0):
            errors.append(f"query {r}: scores not in descending order")
        # 4. IDs must match the reference rank by rank. A mismatch is only
        #    allowed when the two documents' true scores are nearly equal,
        #    since rounding can then swap them; those cases are counted.
        for c in range(k):
            got, want = int(ids[r, c]), int(ref_top[r, c])
            if got == want:
                continue
            if abs(ref_s[r, got] - ref_s[r, want]) < SWAP_TOL:
                excused += 1
            else:
                errors.append(f"query {r} rank {c}: id {got}, expected {want}")
    return errors, excused, err.ravel()


class Tally:
    """Running totals for one backend across all test cases."""

    def __init__(self):
        self.cases = 0       # test cases run
        self.failures = []   # error messages, prefixed with the case name
        self.excused = 0     # near-tie swaps that were allowed
        self.errs = []       # score errors from every case, for max and mean

    def add(self, case, errors, excused, err):
        self.cases += 1
        self.excused += excused
        self.errs.append(err)
        self.failures += [f"{case}: {e}" for e in errors]


def make_case(name, n, d, b, seed, duplicates=False):
    """Write a test corpus and query set to data/verify/<name>/.

    Each case gets its own seed, so the data differs between cases but is the
    same every time the script runs.
    """
    case_dir = os.path.join(WORK, name)
    os.makedirs(case_dir, exist_ok=True)
    corpus_rng, query_rng = (np.random.default_rng(s)
                             for s in np.random.SeedSequence(seed).spawn(2))
    write_unit_vectors(os.path.join(case_dir, "corpus.bin"), n, d, corpus_rng)
    write_unit_vectors(os.path.join(case_dir, "queries.bin"), b, d, query_rng)
    corpus = np.fromfile(os.path.join(case_dir, "corpus.bin"), dtype=np.float32).reshape(n, d)
    queries = np.fromfile(os.path.join(case_dir, "queries.bin"), dtype=np.float32).reshape(b, d)
    if duplicates:
        # Rows 100-109 copy rows 0-9, and every query equals one of the copied
        # rows, so the top results contain exact ties that must break by ID.
        corpus[100:110] = corpus[0:10]
        queries[:] = corpus[np.arange(b) % 10]
        corpus.tofile(os.path.join(case_dir, "corpus.bin"))
        queries.tofile(os.path.join(case_dir, "queries.bin"))
    return case_dir, corpus, queries


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--save", help="write a per-backend summary CSV here")
    a = p.parse_args()

    if not os.path.exists(CPU_BIN):
        sys.exit("bin/search_cpu not found; run `make cpu` first")

    # GPU backends are only tested if the GPU program has been built, which
    # happens on Kaggle. On the Mac they are listed as SKIPPED, never PASS.
    # The MPI version needs the library, an MPI launcher and mpi4py.
    cpu, gpu, mpi_cpu, mpi_gpu = backends()
    have_gpu = os.path.exists(GPU_BIN)
    have_mpi = (os.path.exists(LIB) and shutil.which("mpiexec") is not None
                and importlib.util.find_spec("mpi4py") is not None)
    active = (cpu + (gpu if have_gpu else []) + (mpi_cpu if have_mpi else [])
              + (mpi_gpu if have_mpi and have_gpu else []))
    tallies = {label: Tally() for label, _, _, _ in active}
    determinism = []      # (case, cpu-simd == cpu-openmp, cpu-openmp repeat identical)
    gpu_determinism = []  # (case, gpu-topk/gpu-batched == gpu-coalesced, gpu-coalesced repeat identical, gpu-basic == gpu-coalesced)
    mpi_same = []         # (case, every MPI run == the single-process version it uses)

    # ---- build the list of test cases -------------------------------------
    # Every combination of N, D and B from the grid, each with K = 1, 10 and N
    # (K = N returns the whole corpus sorted). K larger than N is skipped.
    cases = []
    for n, d, b in itertools.product(GRID_N, GRID_D, GRID_B):
        for k in sorted({1, 10, n}):
            if k <= n:
                cases.append((f"n{n}_d{d}_b{b}_k{k}", n, d, b, k, False))
    cases.append(("dup_n257_d130_b9_k10", 257, 130, 9, 10, True))
    # One realistic size, to catch problems that only show up with more data.
    cases.append(("large_n100000_d384_b8_k10", 100000, 384, 8, 10, False))

    # ---- run every backend on every case ----------------------------------
    shutil.rmtree(WORK, ignore_errors=True)
    for i, (name, n, d, b, k, dup) in enumerate(cases):
        case_dir, corpus, queries = make_case(name, n, d, b, seed=1000 + i, duplicates=dup)
        ref_s, ref_top = reference(corpus, queries, k)
        outputs = {}
        for label, binary, extra, max_k in active:
            if max_k is not None and k > max_k:
                continue  # outside what this backend supports (GPU top-K: K <= 32)
            ids, scores, err = run_backend(binary, extra, case_dir, n, d, b, k, label)
            if err is not None:
                tallies[label].add(name, [f"program failed: {err}"], 0, np.array([0.0]))
                continue
            errors, excused, score_err = check(ids, scores, ref_s, ref_top, n)
            # Duplicate rows give exactly equal scores, so there is no rounding
            # excuse: the tie rule (lower ID first) must be followed exactly.
            if dup and excused:
                errors.append(f"{excused} swaps in exact-tie case (expected 0)")
            tallies[label].add(name, errors, excused, score_err)
            outputs[label] = (ids, scores)

        # Determinism. cpu-simd and cpu-openmp run the same arithmetic per document, so they
        # must agree bit for bit regardless of thread count, and running cpu-openmp a
        # second time must give exactly the same output.
        if "cpu-simd" in outputs and "cpu-openmp-t4" in outputs:
            ids_r, scores_r, _ = run_backend(CPU_BIN, ["--backend", "cpu-openmp", "--threads", "4"],
                                             case_dir, n, d, b, k, "cpu-openmp-t4-repeat")
            same_threads = all(np.array_equal(x, y) for x, y in
                               zip(outputs["cpu-simd"], outputs["cpu-openmp-t4"]))
            same_repeat = (ids_r is not None and np.array_equal(ids_r, outputs["cpu-openmp-t4"][0])
                           and np.array_equal(scores_r, outputs["cpu-openmp-t4"][1]))
            determinism.append((name, same_threads, same_repeat))

        # GPU determinism. gpu-topk selects from exactly the same scores as
        # gpu-coalesced, and gpu-batched adds the same products in the same
        # order, so both must return identical results; a repeated gpu-coalesced
        # run must too. gpu-basic also adds in the same order, so it is expected
        # to match bit for bit as well (reported, but not required to pass).
        if "gpu-coalesced" in outputs:
            ids_r, scores_r, _ = run_backend(GPU_BIN, ["--backend", "gpu-coalesced"],
                                             case_dir, n, d, b, k, "gpu-coalesced-repeat")
            same_repeat = (ids_r is not None and np.array_equal(ids_r, outputs["gpu-coalesced"][0])
                           and np.array_equal(scores_r, outputs["gpu-coalesced"][1]))
            tk_same = all(np.array_equal(x, y)
                          for label in ("gpu-topk", "gpu-batched") if label in outputs
                          for x, y in zip(outputs[label], outputs["gpu-coalesced"]))
            v0_same = ("gpu-basic" in outputs and
                       all(np.array_equal(x, y) for x, y in zip(outputs["gpu-basic"], outputs["gpu-coalesced"])))
            gpu_determinism.append((name, tk_same, same_repeat, v0_same))

        # MPI. Each shard is searched with exactly the per-document arithmetic
        # of the single-process version (one thread per rank, so cpu-simd's),
        # so merging the shards must reproduce its output bit for bit.
        pairs = [("mpi-cpu-r2", "cpu-simd"), ("mpi-cpu-r3", "cpu-simd"),
                 ("mpi-gpu-r2", "gpu-batched")]
        pairs = [(m, s) for m, s in pairs if m in outputs and s in outputs]
        if pairs:
            mpi_same.append((name, all(np.array_equal(x, y) for m, s in pairs
                                       for x, y in zip(outputs[m], outputs[s]))))

    # Inputs that are not unit length must be rejected, because the programs
    # rely on the dot product being equal to cosine similarity.
    bad_dir, corpus, queries = make_case("non_unit", 10, 16, 1, seed=99)
    (corpus * 2).tofile(os.path.join(bad_dir, "corpus.bin"))
    rejected = run_backend(CPU_BIN, ["--backend", "cpu-scalar"], bad_dir, 10, 16, 1, 1, "bad")[2] is not None
    if have_gpu:
        rejected &= run_backend(GPU_BIN, ["--backend", "gpu-coalesced"], bad_dir, 10, 16, 1, 1, "bad-gpu")[2] is not None
    if have_mpi:
        _, binary, extra, _ = mpi_cpu[0]
        rejected &= run_backend(binary, extra, bad_dir, 10, 16, 1, 1, "bad-mpi")[2] is not None

    shutil.rmtree(WORK, ignore_errors=True)

    # ---- report -----------------------------------------------------------
    # One row per backend: cases run, largest and average score error,
    # excused near-tie swaps, and PASS / FAIL / SKIPPED.
    ok = True
    print(f"{len(cases)} cases (grid N={GRID_N}, D={GRID_D}, B={GRID_B}, K in 1/10/N, "
          f"plus duplicates and N=100000)\n")
    print(f"{'backend':<18} {'cases':>5} {'max err':>10} {'mean err':>10} "
          f"{'excused':>8} {'result':>8}")
    rows = []
    for label, _, _, _ in cpu + gpu + mpi_cpu + mpi_gpu:
        if label not in tallies:
            print(f"{label:<18} {'-':>5} {'-':>10} {'-':>10} {'-':>8} {'SKIPPED':>8}")
            rows.append((label, 0, "", "", "", "SKIPPED"))
            continue
        t = tallies[label]
        errs = np.concatenate(t.errs)
        result = "PASS" if not t.failures else "FAIL"
        ok &= not t.failures
        print(f"{label:<18} {t.cases:>5} {errs.max():>10.2e} {errs.mean():>10.2e} "
              f"{t.excused:>8} {result:>8}")
        rows.append((label, t.cases, f"{errs.max():.3e}", f"{errs.mean():.3e}", t.excused, result))

    det_threads = all(x[1] for x in determinism)
    det_repeat = all(x[2] for x in determinism)
    ok &= det_threads and det_repeat and rejected
    print(f"\ncpu-simd == cpu-openmp bit for bit:     {'PASS' if det_threads else 'FAIL'}")
    print(f"cpu-openmp repeated run identical:      {'PASS' if det_repeat else 'FAIL'}")
    print(f"Non-unit input rejected:                {'PASS' if rejected else 'FAIL'}")
    if have_gpu:
        tk_same = all(x[1] for x in gpu_determinism)
        v1_repeat = all(x[2] for x in gpu_determinism)
        v0_same = all(x[3] for x in gpu_determinism)
        ok &= tk_same and v1_repeat
        print(f"gpu-topk, gpu-batched == gpu-coalesced: {'PASS' if tk_same else 'FAIL'}")
        print(f"gpu-coalesced repeated run identical:   {'PASS' if v1_repeat else 'FAIL'}")
        print(f"gpu-basic == gpu-coalesced (info only): {'yes' if v0_same else 'no'}")
    else:
        print("GPU checks:                             SKIPPED (bin/search_gpu not built)")
    if have_mpi:
        mpi_ok = all(x[1] for x in mpi_same)
        ok &= mpi_ok
        print(f"MPI == single process bit for bit:      {'PASS' if mpi_ok else 'FAIL'}")
    else:
        print("MPI checks:                             SKIPPED (needs bin/libsearch.so, mpiexec, mpi4py)")

    # Show the first few failures per backend, enough to start debugging.
    for label in tallies:
        for f in tallies[label].failures[:10]:
            print(f"  {label}: {f}")

    if a.save:
        os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
        with open(a.save, "w") as f:
            f.write("backend,cases,max_score_err,mean_score_err,excused_swaps,result\n")
            for row in rows:
                f.write(",".join(str(x) for x in row) + "\n")
        print(f"\nwrote {a.save}")

    # The exit code lets other scripts (and the Kaggle cell) stop if anything failed.
    print("\nOVERALL:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
