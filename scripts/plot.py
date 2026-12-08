"""Draw the report figures and tables from the run_experiments.py results.

Usage:
    python scripts/plot.py --kaggle results/kaggle1 [--repeat results/kaggle2] [--mac results/mac]
                           [--out figures] [--quick]

Writes OUT/*.png and OUT/tables.md. Every time is the median over the
measured repetitions of a configuration (both rounds), with the interquartile
range (IQR) as its spread. A figure only ever shows one platform. Parts whose
results are missing are skipped.
"""

import argparse
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from run_experiments import D, GPU_KERNELS, KEYS, M  # noqa: E402

N_REF, PER_THREAD = M, 250000  # corpus size of E3-E6, E8 and documents per thread of E7 (--quick: / 100)

CPU_VERSIONS = ["cpu-scalar", "cpu-simd", "cpu-openmp"]
STAGES = {"cpu": ["score_ms", "select_ms"],
          "gpu": ["h2d_ms", "score_ms", "topk_ms", "d2h_ms", "host_select_ms", "init_ms", "upload_ms",
                  "sm_mhz", "temp_c"],
          "mpi": ["local_ms", "gather_ms", "merge_ms", "sm_mhz", "temp_c"]}
T4_GFLOPS, T4_GBS = 8100, 320  # datasheet peaks used for the roofline


def load(folder):
    """{program: one row per configuration} with search time statistics and stage medians."""
    out = {}
    for prog, keys in KEYS.items():
        path = os.path.join(folder, prog + ".csv")
        if not os.path.exists(path):
            continue
        g = pd.read_csv(path).groupby(list(keys))
        s = g["search_ms"]
        out[prog] = pd.DataFrame({"med": s.median(), "q1": s.quantile(0.25), "q3": s.quantile(0.75),
                                  "cv": s.std() / s.mean(), "reps": s.size()}
                                 ).join(g[STAGES[prog]].median()).reset_index()
    return out


def pick(df, **kw):
    for k, v in kw.items():
        df = df[df[k] == v]
    return df


def one(df, **kw):
    """The single configuration matching kw, or None."""
    df = pick(df, **kw)
    return df.iloc[0] if len(df) else None


def f(x, digits=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.0f}" if abs(x) >= 10**digits else f"{x:.{digits}g}"


def table(title, header, rows, note=""):
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in rows]
    return "\n".join(lines + ([""] + [note] if note else []) + ["", ""])


def cpu_row(r, backend, n, b):
    """CPU configuration standing in for b queries (one block of 8 for b >= 8), per query."""
    cpu = r["cpu"]
    t = cpu.threads.max() if backend == "cpu-openmp" else 1
    row = one(cpu, backend=backend, n=n, b=min(b, 8), threads=t)
    return None if row is None else row.med / row.b


def runtime_vs_n(r, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, b in zip(axes, (1, 64)):
        for be in CPU_VERSIONS:
            d = pick(r["cpu"], backend=be, b=min(b, 8))
            if be == "cpu-openmp":
                d = pick(d, threads=r["cpu"].threads.max())
            d = d[d.n.isin(r["gpu"].n)].sort_values("n")  # E2 sizes only, not E7's
            ax.plot(d.n, d.med / d.b, "o--", label=be)
        for be in GPU_KERNELS:
            d = pick(r["gpu"], backend=be, b=b, block=256).sort_values("n")
            ax.plot(d.n, d.med / b, "s-", label=be)
        ax.set(xscale="log", yscale="log", xlabel="corpus size N (documents)", title=f"B = {b} queries")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("search time per query (ms)")
    axes[1].legend()
    fig.suptitle(f"Search time vs corpus size (Kaggle, D = {D}, K = 10)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "runtime_vs_n.png"), dpi=200)


def breakdown_vs_b(r, out):
    stages = ["h2d_ms", "score_ms", "topk_ms", "d2h_ms", "host_select_ms"]
    names = ["query copy", "score kernel", "top-K kernel", "copy back", "host select", "other"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, b in zip(axes, (1, 8, 64, 256)):
        for x, be in enumerate(GPU_KERNELS):
            row = one(r["gpu"], backend=be, n=N_REF, b=b, block=256)
            if row is None:
                continue
            vals = [row[s] / b for s in stages]
            vals.append(max(0.0, row.med / b - sum(vals)))
            bottom = 0.0
            for i, v in enumerate(vals):
                ax.bar(x, v, bottom=bottom, color=f"C{i}", label=names[i] if x == 0 else None)
                bottom += v
        cpu = cpu_row(r, "cpu-openmp", N_REF, b)
        if cpu is not None:
            ax.bar(3, cpu, color="0.6", label="cpu-openmp (total)")
        ax.set_xticks(range(4), GPU_KERNELS + ["cpu-openmp"], rotation=30, ha="right")
        ax.set_title(f"B = {b}")
    axes[0].set_ylabel("time per query (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center right", fontsize=8)
    fig.suptitle(f"Where the search time goes, by batch size (Kaggle, N = {N_REF:,})")
    fig.tight_layout(rect=(0, 0, 0.88, 1))
    fig.savefig(os.path.join(out, "breakdown_vs_b.png"), dpi=200)


def cpu_scaling(platforms):
    """{platform: (strong rows, weak rows)}: (threads, median ms, speedup or efficiency)."""
    res = {}
    for name, r in platforms.items():
        cpu = pick(r["cpu"], backend="cpu-openmp", b=8)
        strong = pick(cpu, n=N_REF).sort_values("threads")
        weak = cpu[cpu.n == PER_THREAD * cpu.threads].sort_values("threads")
        if len(strong) and len(weak):
            t1, w1 = strong.med.iloc[0], weak.med.iloc[0]
            res[name] = ([(t, m, t1 / m) for t, m in zip(strong.threads, strong.med)],
                         [(t, m, w1 / m) for t, m in zip(weak.threads, weak.med)])
    return res


def plot_cpu_scaling(res, out):
    fig, axes = plt.subplots(len(res), 2, figsize=(9, 3.4 * len(res)), squeeze=False)
    for (name, (strong, weak)), (a1, a2) in zip(res.items(), axes):
        t = [s[0] for s in strong]
        a1.plot(t, [s[2] for s in strong], "o-", label="measured")
        a1.plot(t, t, "k--", label="ideal")
        a1.set(title=f"{name}: strong scaling, N = {N_REF:,}", xlabel="threads", ylabel="speedup")
        a1.legend()
        t = [w[0] for w in weak]
        a2.plot(t, [w[2] for w in weak], "o-")
        a2.axhline(1, color="k", ls="--")
        a2.set(title=f"{name}: weak scaling, {PER_THREAD:,} per thread", xlabel="threads",
               ylabel="efficiency", ylim=(0, 1.1))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cpu_scaling.png"), dpi=200)


def mpi_rows(m):
    """MPI configurations with their communication share, strong speedup and weak efficiency."""
    rows = []
    for _, x in m.sort_values(["backend", "b", "n", "ranks", "threads"]).iterrows():
        base = dict(backend=x.backend, b=x.b, ranks=1, threads=1)
        strong = one(m, n=x.n, **base)
        weak = one(m, n=x.n // x.ranks, **base) if x.ranks > 1 and x.threads == 1 else None
        rows.append((x, (x.gather_ms + x.merge_ms) / x.med,
                     None if strong is None else strong.med / x.med,
                     None if weak is None else weak.med / x.med))
    return rows


def plot_mpi(platforms, out):
    panels = [(name, be) for name, r in platforms.items() if "mpi" in r
              for be in ("gpu-batched", "cpu-openmp") if len(pick(r["mpi"], backend=be, n=N_REF))]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(4.5 * len(panels), 3.8), squeeze=False)
    for ax, (name, be) in zip(axes[0], panels):
        d = pick(platforms[name]["mpi"], backend=be, n=N_REF).sort_values(["b", "threads", "ranks"])
        labels = [f"{x.ranks}x{x.threads}, B={x.b}" for x in d.itertuples()]
        ax.bar(range(len(d)), d.med, color=[f"C{list(sorted(set(d.b))).index(b)}" for b in d.b])
        for i, x in enumerate(d.itertuples()):
            ax.text(i, x.med, f"{(x.gather_ms + x.merge_ms) / x.med:.1%}", ha="center", va="bottom",
                    fontsize=7)
        ax.set_xticks(range(len(d)), labels, rotation=40, ha="right", fontsize=8)
        ax.set(title=f"{name}: {be}, N = {N_REF:,}", ylabel="search time (ms)")
    fig.suptitle("MPI search time by ranks x threads per rank (label: gather + merge share)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "mpi.png"), dpi=200)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--kaggle", help="Kaggle results folder")
    p.add_argument("--repeat", help="second Kaggle session, compared with --kaggle")
    p.add_argument("--mac", help="Mac results folder")
    p.add_argument("--out", default="figures")
    p.add_argument("--quick", action="store_true", help="results from run_experiments.py --quick")
    a = p.parse_args()
    global N_REF, PER_THREAD
    if a.quick:
        N_REF, PER_THREAD = N_REF // 100, PER_THREAD // 100
    os.makedirs(a.out, exist_ok=True)

    platforms = {name: load(folder) for name, folder in (("Kaggle", a.kaggle), ("Apple M4", a.mac)) if folder}
    k = platforms.get("Kaggle", {})
    md = ["# Experiment tables", "",
          "Times are medians over the measured repetitions; IQR is the interquartile range.", "", ""]

    if "cpu" in k and "gpu" in k:
        runtime_vs_n(k, a.out)
        breakdown_vs_b(k, a.out)

        # Headline: every version at N = 10^6, per query.
        rows = []
        for b in (1, 64):
            scalar, omp = cpu_row(k, "cpu-scalar", N_REF, b), cpu_row(k, "cpu-openmp", N_REF, b)
            for be in CPU_VERSIONS + GPU_KERNELS:
                if be.startswith("cpu"):
                    row = one(k["cpu"], backend=be, n=N_REF, b=min(b, 8),
                              threads=k["cpu"].threads.max() if be == "cpu-openmp" else 1)
                    setup = None
                else:
                    row = one(k["gpu"], backend=be, n=N_REF, b=b, block=256)
                    setup = None if row is None else row.init_ms + row.upload_ms
                if row is None:
                    continue
                per_q = row.med / row.b
                gain = None if setup is None or omp is None else omp - per_q
                rows.append((b, be, f(per_q), f"{f(row.q1 / row.b)}-{f(row.q3 / row.b)}",
                             f(scalar / per_q if scalar else None), f(omp / per_q if omp else None),
                             f(setup, 4), f(setup / gain, 3) if gain and gain > 0 else "-"))
        md.append(table(f"Headline: N = {N_REF:,}, D = {D}, K = 10 (Kaggle)",
                        ["B", "version", "ms per query", "IQR", "speedup vs cpu-scalar",
                         "speedup vs cpu-openmp", "GPU setup ms", "break-even queries"], rows,
                        "CPU times for B = 64 are measured on one block of 8 queries. GPU setup is CUDA "
                        "initialization plus corpus upload, paid once; break-even is how many queries it "
                        "takes for the GPU's lower time per query to repay it against cpu-openmp."))

        rows = []
        for b in (1, 8, 64, 256):
            for be in GPU_KERNELS:
                row = one(k["gpu"], backend=be, n=N_REF, b=b, block=256)
                if row is not None:
                    rows.append((b, be, f(row.med / b), f(row.score_ms / row.med * 100, 2),
                                 f(row.topk_ms / row.med * 100, 2),
                                 f((row.d2h_ms + row.host_select_ms) / row.med * 100, 2), f(row.sm_mhz, 4)))
        md.append(table(f"Batch size (E3): share of GPU search time, N = {N_REF:,}",
                        ["B", "version", "ms per query", "score kernel %", "top-K kernel %",
                         "copy back + host select %", "SM clock MHz"], rows))

        rows = []
        for be in ["gpu-basic"] + GPU_KERNELS:
            row = one(k["gpu"], backend=be, n=N_REF, b=64, block=256)
            if row is None:
                continue
            passes = math.ceil(64 / 8) if be == "gpu-batched" else 64  # corpus reads per batch
            flops, nbytes = 2 * N_REF * D * 64, 4 * N_REF * D * passes
            gflops = flops / row.score_ms / 1e6
            ceiling = min(T4_GFLOPS, flops / nbytes * T4_GBS)
            rows.append((be, f(row.med), f(row.score_ms), f(nbytes / row.score_ms / 1e6), f(gflops),
                         f(gflops / ceiling * 100, 2), f(row.sm_mhz, 4)))
        md.append(table(f"Kernel variants (E4): N = {N_REF:,}, B = 64",
                        ["version", "search ms", "score kernel ms", "GB/s read", "GFLOP/s",
                         "% of roofline", "SM clock MHz"], rows,
                        f"Roofline: min({T4_GFLOPS} GFLOP/s, intensity x {T4_GBS} GB/s), T4 datasheet. "
                        "GB/s counts each pass over the corpus (one per query, one per 8 queries for "
                        "gpu-batched)."))

        rows = [(int(x.block), f(x.score_ms), f(x.med))
                for x in pick(k["gpu"], backend="gpu-coalesced", n=N_REF, b=64).sort_values("block").itertuples()]
        md.append(table(f"Block size (E5): gpu-coalesced, N = {N_REF:,}, B = 64",
                        ["threads per block", "score kernel ms", "search ms"], rows))

        clocks = k["gpu"].sm_mhz.dropna()
        if len(clocks):
            md.append(f"GPU SM clock while busy, across GPU configurations: min {clocks.min():.0f}, "
                      f"median {clocks.median():.0f}, max {clocks.max():.0f} MHz; highest temperature "
                      f"{k['gpu'].temp_c.max():.0f} C.\n\n")

    res = cpu_scaling({n: r for n, r in platforms.items() if "cpu" in r})
    if res:
        plot_cpu_scaling(res, a.out)
        rows = [(name, t, f(m), f(s), f(s / t), f(weak[i][2]) if i < len(weak) else "-")
                for name, (strong, weak) in res.items() for i, (t, m, s) in enumerate(strong)]
        md.append(table("CPU scaling (E6, E7): cpu-openmp, B = 8",
                        ["platform", "threads", f"ms (N = {N_REF:,})", "speedup", "efficiency",
                         f"weak efficiency ({PER_THREAD:,} per thread)"], rows))

    rows = []
    for name, r in platforms.items():
        if "mpi" in r:
            for x, comm, strong, weak in mpi_rows(r["mpi"]):
                rows.append((name, x.backend, x.ranks, x.threads, x.n, x.b, f(x.local_ms), f(x.gather_ms),
                             f(x.merge_ms), f(x.med), f(comm * 100, 2), f(strong), f(weak)))
    if rows:
        plot_mpi(platforms, a.out)
        md.append(table("MPI (E8)", ["platform", "backend", "ranks", "threads", "N", "B", "local ms",
                                     "gather ms", "merge ms", "search ms", "gather + merge %",
                                     "speedup vs 1 rank", "weak efficiency"], rows,
                        "Speedup compares with 1 rank x 1 thread at the same N; weak efficiency compares "
                        "with 1 rank holding N / ranks documents."))

    # Stability: noisy configurations, and the second session against the first.
    rows = [(name, prog, ", ".join(f"{c}={x[c]}" for c in KEYS[prog]), f(x.med), f"{x.cv * 100:.1f}")
            for name, r in platforms.items() for prog, df in r.items()
            for _, x in df[(df.cv > 0.05) & (df.med >= 1)].iterrows()]
    md.append(table("Configurations of at least 1 ms with coefficient of variation above 5%",
                    ["platform", "program", "configuration", "median ms", "CV %"], rows,
                    "Runs under 1 ms are left out: at that scale scheduling jitter alone exceeds 5%.")
              if rows else "No configuration of at least 1 ms has a coefficient of variation above 5%.\n\n")
    if a.repeat and k:
        rep = load(a.repeat)
        diffs = []
        for prog, df in rep.items():
            if prog in k:
                both = df.merge(k[prog], on=list(KEYS[prog]), suffixes=("_2", "_1"))
                diffs += [(prog, ", ".join(f"{c}={x[c]}" for c in KEYS[prog]), (x.med_2 / x.med_1 - 1) * 100)
                          for _, x in both.iterrows()]
        if diffs:
            big = [(p_, c, f"{d:+.1f}") for p_, c, d in diffs if abs(d) > 5]
            md.append(f"Second session: {len(diffs)} configurations repeated; median change "
                      f"{pd.Series([d for *_, d in diffs]).abs().median():.1f}%, "
                      f"{len(big)} changed by more than 5%.\n\n")
            if big:
                md.append(table("Repeated configurations that changed by more than 5%",
                                ["program", "configuration", "change %"], big))

    with open(os.path.join(a.out, "tables.md"), "w") as fh:
        fh.write("\n".join(md))
    print(f"wrote {a.out}/tables.md and figures: "
          + ", ".join(sorted(x for x in os.listdir(a.out) if x.endswith(".png"))))


if __name__ == "__main__":
    main()
