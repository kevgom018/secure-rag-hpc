"""Run the timing experiments E2-E8 (docs/plan.md, section 9) and save the results as CSV.

Each configuration runs as its own process: 5 warm-up repetitions, then 10
measured (1 and 5 for cpu-scalar at N >= 10^6, where one repetition takes
seconds). Every configuration runs in two rounds, and the second round goes
through the list in reverse order, so slow changes during a session (heat,
clock speed, background load) affect all versions about equally. Only one
program runs at a time, so the CPU and GPU are never timed together.

The CPU handles queries in blocks of 8, one block after another, so its time
for B >= 8 queries is B/8 times its time for one block. For B >= 8 the CPU is
timed on 8 queries and compared per query.

Results go to OUT/cpu.csv, gpu.csv and mpi.csv: the CSV lines printed by
search_cpu, search_gpu and mpi_search.py with the round in front. GPU rows
also get the median SM clock (MHz) and highest temperature (C) of the GPUs
while they were busy. Configurations already in the files are skipped, so an
interrupted session can rerun the same command.

Usage:
    python scripts/run_experiments.py --out results/kaggle1 [--experiments E2,E4] [--data DIR] [--quick]

Without --experiments it runs E2-E8 on a machine with a GPU and E6-E8
otherwise. The data directory needs about 6 GB (10 GB on a 10-core CPU).
"""

import argparse
import csv
import importlib.util
import os
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, K, MAX_B = 384, 10, 256
GPU_KERNELS = ["gpu-coalesced", "gpu-topk", "gpu-batched"]
M = 10**6

# A configuration is a tuple (program, *values), with the values named by
# KEYS[program]; the same columns identify it in the program's CSV output.
KEYS = {"cpu": ("backend", "n", "b", "threads"),
        "gpu": ("backend", "n", "b", "block"),
        "mpi": ("backend", "ranks", "threads", "n", "b")}


def experiments(threads, gpus):
    t_max = threads[-1]

    def cpu(n, b):  # the three CPU versions; B >= 8 is timed on one block of 8
        b = min(b, 8)
        return [("cpu", "cpu-scalar", n, b, 1), ("cpu", "cpu-simd", n, b, 1),
                ("cpu", "cpu-openmp", n, b, t_max)]

    def gpu(backend, n, b, block=256):
        return ("gpu", backend, n, b, block)

    return {
        # Problem size, CPU vs GPU
        "E2": [c for n in (10**3, 10**4, 10**5, M, 2 * M) for b in (1, 64)
               for c in cpu(n, b) + [gpu(be, n, b) for be in GPU_KERNELS]],
        # Batch size, with the GPU time split into stages
        "E3": [c for b in (1, 8, 64, 256)
               for c in [gpu(be, M, b) for be in GPU_KERNELS] + cpu(M, b)[2:]],
        # Kernel variants
        "E4": [gpu(be, M, 64) for be in ["gpu-basic"] + GPU_KERNELS],
        # GPU block size
        "E5": [gpu("gpu-coalesced", M, 64, block) for block in (64, 128, 256, 512)],
        # CPU strong and weak scaling (250,000 documents per thread)
        "E6": [("cpu", "cpu-openmp", M, 8, t) for t in threads],
        "E7": [("cpu", "cpu-openmp", 250000 * t, 8, t) for t in threads],
        # MPI: GPU ranks (strong at N = 10^6, weak at 10^6 per rank), CPU ranks
        # (strong, the same 4 cores split between ranks and threads, weak)
        "E8": [("mpi", "gpu-batched", r, 1, M, b) for r in range(1, gpus + 1) for b in (8, 64)]
              + [("mpi", "gpu-batched", r, 1, M * r, 64) for r in range(2, gpus + 1)]
              + [("mpi", "cpu-openmp", r, t, M, 8) for r, t in ((1, 1), (2, 1), (4, 1), (1, 4), (2, 2))]
              + [("mpi", "cpu-openmp", r, 1, 250000 * r, 8) for r in (1, 2)],
    }


def run(cmd, **kw):
    # stdin is closed because mpiexec forwards it (see scripts/verify.py).
    return subprocess.run([str(x) for x in cmd], stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, cwd=ROOT, **kw)


def gpu_count():
    if not shutil.which("nvidia-smi") or not os.path.exists(os.path.join(ROOT, "bin", "search_gpu")):
        return 0
    return sum(line.startswith("GPU ") for line in run(["nvidia-smi", "-L"]).stdout.splitlines())


def timed(cmd, gpus):
    """Run cmd; with gpus > 0 also sample the clock and temperature of GPUs 0..gpus-1."""
    smi = None
    if gpus:
        smi = subprocess.Popen(["nvidia-smi", "-i", ",".join(str(i) for i in range(gpus)),
                                "--query-gpu=utilization.gpu,clocks.sm,temperature.gpu",
                                "--format=csv,noheader,nounits", "-lms", "100"],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    r = run(cmd)
    clock = ",,"
    if smi:
        smi.terminate()
        samples = []
        for line in smi.communicate()[0].splitlines():
            try:
                samples.append([float(v) for v in line.split(",")])
            except ValueError:
                pass
        busy = [s for s in samples if s[0] > 0]
        if busy:
            clock = f",{statistics.median(s[1] for s in busy):.0f},{max(s[2] for s in busy):.0f}"
    return r, clock


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, help="results folder, e.g. results/kaggle1")
    p.add_argument("--experiments", help="comma-separated, e.g. E2,E4,E8")
    p.add_argument("--data", default=os.path.join(ROOT, "data", "exp"), help="folder for generated vectors")
    p.add_argument("--quick", action="store_true",
                   help="N divided by 100 and 2 repetitions, to test the pipeline (no environment record)")
    a = p.parse_args()

    cores = os.cpu_count()
    threads = sorted({t for t in (1, 2, 4, 8) if t <= cores} | {cores})
    gpus = gpu_count()
    has_mpi = (shutil.which("mpiexec") and importlib.util.find_spec("mpi4py")
               and os.path.exists(os.path.join(ROOT, "bin", "libsearch.so")))
    table = experiments(threads, gpus)
    names = a.experiments.split(",") if a.experiments else \
        [e for e in table if gpus or e in ("E6", "E7", "E8")]
    if any(e not in table for e in names):
        p.error(f"experiments are {', '.join(table)}")

    configs = []
    for c in dict.fromkeys(c for e in names for c in table[e]):  # in order, without repeats
        if a.quick:
            c = c[:-2] + (max(K, c[-2] // 100), c[-1]) if c[0] == "mpi" else c[:2] + (max(K, c[2] // 100),) + c[3:]
        uses_gpu = c[0] == "gpu" or c[1].startswith("gpu")
        if (uses_gpu and not gpus) or (c[0] == "mpi" and not has_mpi):
            continue
        configs.append(c)
    configs = list(dict.fromkeys(configs))
    print(f"{len(configs)} configurations x 2 rounds; {gpus} GPU(s), MPI {'yes' if has_mpi else 'no'}, "
          f"threads {threads}")

    os.makedirs(a.out, exist_ok=True)
    if not a.quick:
        print(run(["bash", "scripts/env_info.sh", os.path.basename(os.path.normpath(a.out))]).stdout.strip())

    # Configurations already measured, as (program, round, *values) with values as strings.
    done = set()
    for prog, keys in KEYS.items():
        path = os.path.join(a.out, prog + ".csv")
        if os.path.exists(path):
            with open(path) as f:
                done |= {(prog, row["round"], *(row[k] for k in keys)) for row in csv.DictReader(f)}

    def corpus(n):
        folder = os.path.join(a.data, f"n{n}")
        if not os.path.exists(os.path.join(folder, "queries.bin")):  # written last by make_data
            run([sys.executable, "scripts/make_data.py", "--n", n, "--d", D, "--b", MAX_B, "--out", folder],
                check=True)
        return os.path.join(folder, "corpus.bin")

    def queries(b):  # the first b queries; every corpus folder holds the same queries
        path = os.path.join(a.data, f"queries_b{b}.bin")
        if not os.path.exists(path):
            base = os.path.join(os.path.dirname(corpus(K)), "queries.bin")
            np.fromfile(base, np.float32, count=b * D).tofile(path)
        return path

    failed = []
    start = time.time()
    order = [(0, c) for c in configs] + [(1, c) for c in reversed(configs)]
    for i, (rnd, c) in enumerate(order, 1):
        prog, backend, values = c[0], c[1], c[1:]
        if (prog, str(rnd), *map(str, values)) in done:
            continue
        cfg = dict(zip(KEYS[prog], values))
        n, b = cfg["n"], cfg["b"]
        warmup, reps = (1, 5) if backend == "cpu-scalar" and n >= M else (5, 10)
        if a.quick:
            warmup, reps = 1, 2
        data = ["--backend", backend, "--corpus", corpus(n), "--queries", queries(b),
                "--n", n, "--d", D, "--b", b, "--k", K, "--warmup", warmup, "--reps", reps]
        if prog == "cpu":
            cmd, gpus_used = ["bin/search_cpu", *data, "--threads", cfg["threads"]], 0
        elif prog == "gpu":
            cmd, gpus_used = ["bin/search_gpu", *data, "--block", cfg["block"]], 1
        else:
            cmd = ["mpiexec", "-n", cfg["ranks"], "--oversubscribe", "--bind-to", "none",
                   sys.executable, "scripts/mpi_search.py", *data, "--threads", cfg["threads"]]
            gpus_used = cfg["ranks"] if backend.startswith("gpu") else 0

        t0 = time.time()
        r, clock = timed(cmd, gpus_used)
        label = " ".join(f"{k}={v}" for k, v in cfg.items())
        if r.returncode != 0:
            failed.append(f"{prog} {label}")
            print(f"[{i}/{len(order)}] FAILED {prog} {label}\n{r.stderr.strip()[-2000:]}", flush=True)
            continue
        header, *rows = r.stdout.splitlines()
        path = os.path.join(a.out, prog + ".csv")
        new = not os.path.exists(path)
        with open(path, "a") as f:
            if new:
                f.write("round," + header + ("" if prog == "cpu" else ",sm_mhz,temp_c") + "\n")
            f.writelines(f"{rnd},{row}{'' if prog == 'cpu' else clock}\n" for row in rows)
        print(f"[{i}/{len(order)}] round {rnd + 1}  {prog} {label}  {time.time() - t0:.1f} s", flush=True)

    print(f"finished in {(time.time() - start) / 60:.1f} min, {len(failed)} failed")
    for f in failed:
        print("  failed:", f)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
