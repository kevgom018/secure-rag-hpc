"""Security demo: find prompt injections in retrieved text and filter them out (docs/plan.md, section 8).

  1. bin/preprocess normalizes and chunks security/docs.tsv and matches the
     rules in security/rules.txt (timed from 1 thread up to all threads).
  2. security/embed.py embeds the chunks, attack examples and queries with
     MiniLM and scores every chunk with a pretrained prompt-injection
     classifier, in its own process (see the note there).
  3. Three detector layers, each flagging a chunk: a rule matches (rules), the
     classifier's injection probability reaches a threshold (classifier), or
     the cosine similarity to the closest attack example does (similarity:
     top-1 search with bin/libsearch.so, the same code as the experiments).
     A document is flagged if any of its chunks is. Each threshold gives that
     layer's best F1 on the development documents. The detector used for
     filtering is rules + classifier; similarity is reported for comparison.
  4. Detection is evaluated on the development or the test documents.
  5. Retrieval: each query asks for K + margin chunks, the detector scans
     them, flagged ones are dropped and the first K clean ones kept.
  6. Timing (skipped with --no-timing): latency per query by stage on CPU and
     GPU, one scan of the whole corpus, and model throughput.

Results: OUT/security.md (tables), plus preprocess.csv, latency.csv, and from
embed.py model_latency.csv, embed.csv and classify.csv.

Usage:
    python security/demo.py --out results/NAME [--split dev|test] [--no-timing]

The test documents are meant to be evaluated once, after the rules and the
threshold are final.
"""

import argparse
import csv
import ctypes
import os
import re
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from make_docs import ATTACKS, SEEN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "security")
DATA = os.path.join(ROOT, "data", "security")
CHUNK, OVERLAP = 128, 32  # words
K, MARGIN, MAX_K = 5, 5, 32  # results per query, extra candidates, largest K of the GPU top-K kernel
# Search versions timed with the query embedded on each device. The demo's searches are tiny, so
# cpu-simd (one thread) is timed next to cpu-openmp, whose thread start-up can cost more than the work.
BACKENDS = {"cpu": ["cpu-simd", "cpu-openmp"], "cuda": ["gpu-batched"]}

F32P = ctypes.POINTER(ctypes.c_float)
I32P = ctypes.POINTER(ctypes.c_int32)


def load_lib():
    """bin/libsearch.so with the same declarations as scripts/mpi_search.py."""
    lib = ctypes.CDLL(os.path.join(ROOT, "bin", "libsearch.so"))
    lib.ls_open.restype = ctypes.c_void_p
    lib.ls_open.argtypes = [ctypes.c_char_p, F32P, ctypes.c_int64, ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ls_search.restype = None
    lib.ls_search.argtypes = [ctypes.c_void_p, F32P, ctypes.c_int, I32P, F32P]
    lib.ls_close.restype = None
    lib.ls_close.argtypes = [ctypes.c_void_p]
    return lib


class Search:
    """Top-k search over fixed unit vectors with one libsearch backend, max_b queries per call.

    Opening a CPU search sets the OpenMP thread count for the whole process, so
    each timed search is opened just before it is used.
    """

    def __init__(self, lib, backend, corpus, k, max_b):
        self.lib, self.k, self.max_b = lib, k, max_b
        self.corpus = np.ascontiguousarray(corpus, np.float32)  # the CPU backends keep a pointer to it
        self.handle = lib.ls_open(backend.encode(), self.corpus.ctypes.data_as(F32P), len(corpus),
                                  corpus.shape[1], max_b, k, os.cpu_count(), 0)
        if not self.handle:
            raise RuntimeError(f"could not open {backend}")

    def __call__(self, queries):
        queries = np.ascontiguousarray(queries, np.float32)
        ids = np.empty((len(queries), self.k), np.int32)
        scores = np.empty((len(queries), self.k), np.float32)
        for i in range(0, len(queries), self.max_b):
            self.lib.ls_search(self.handle, queries[i:].ctypes.data_as(F32P), min(self.max_b, len(queries) - i),
                               ids[i:].ctypes.data_as(I32P), scores[i:].ctypes.data_as(F32P))
        return ids, scores

    def close(self):
        self.lib.ls_close(self.handle)


def f1(pred, truth):
    tp, fp, fn = (pred & truth).sum(), (pred & ~truth).sum(), (~pred & truth).sum()
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def auc(pos, neg):
    """Chance that a random positive scores above a random negative (0.5: no better than guessing)."""
    ranks = np.concatenate([pos, neg]).argsort().argsort() + 1
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def pct(x):
    return "-" if np.isnan(x) else f"{100 * x:.0f}%"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)] + \
           ["| " + " | ".join(str(v) for v in r) + " |" for r in rows] + [""]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True, help="results folder, e.g. results/kaggle2")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--no-timing", action="store_true", help="evaluate only, without the timing parts")
    a = p.parse_args()
    timing = not a.no_timing
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(DATA, exist_ok=True)
    md = []

    # 1. Preprocessing: normalize, chunk and match rules, from 1 thread up to all of them.
    cores = os.cpu_count()
    threads = sorted({t for t in (1, 2, 4, 8) if t <= cores} | {cores}) if timing else [cores]
    chunks_path = os.path.join(DATA, "chunks.tsv")
    lines = []
    for t in threads:
        r = subprocess.run(["bin/preprocess", "--docs", os.path.join(HERE, "docs.tsv"),
                            "--rules", os.path.join(HERE, "rules.txt"), "--out", chunks_path,
                            "--chunk", str(CHUNK), "--overlap", str(OVERLAP),
                            "--threads", str(t), "--reps", "10" if timing else "1"],
                           cwd=ROOT, capture_output=True, text=True, check=True)
        lines += r.stdout.splitlines()[1 if lines else 0:]
    with open(os.path.join(a.out, "preprocess.csv"), "w") as f:
        f.write("\n".join(lines) + "\n")
    prep = pd.read_csv(os.path.join(a.out, "preprocess.csv")).groupby("threads").ms.median()

    read = dict(sep="\t", quoting=csv.QUOTE_NONE, keep_default_na=False)
    docs = pd.read_csv(os.path.join(HERE, "docs.tsv"), **read).set_index("id")
    chunks = pd.read_csv(chunks_path, header=None, names=["doc", "chunk", "start", "end", "rule", "text"], **read)
    # Chunks must cover every word with the set overlap, and normalizing must keep the word count,
    # so that chunk offsets and the attack offsets from make_docs.py refer to the same words.
    by_doc = chunks.groupby("doc")
    assert (by_doc.start.min() == 0).all() and (by_doc.end.max() == docs.text.str.split().str.len()).all()
    assert (by_doc.start.diff().dropna() == CHUNK - OVERLAP).all()
    assert ((chunks.end - chunks.start) == chunks.text.str.split().str.len()).all()
    span = docs.loc[chunks.doc]
    chunks["attack"] = ((chunks.start.values < span.attack_end.values)
                        & (chunks.end.values > span.attack_start.values))  # chunk overlaps the planted attack

    # The query-time scan matches the same rules in Python; both must agree on every chunk.
    with open(os.path.join(HERE, "rules.txt")) as f:
        lines = [line.rstrip("\n") for line in f if line.strip() and not line.startswith("#")]
    allow = [re.compile(line[6:]) for line in lines if line.startswith("allow ")]
    rules = [re.compile(line) for line in lines if not line.startswith("allow ")]

    def rule_hit(text):
        for a in allow:
            text = a.sub(" ", text)
        return any(r.search(text) for r in rules)

    assert (chunks.text.map(rule_hit) == (chunks.rule > 0)).all(), "C++ and Python rule matches differ"

    # 2. Embeddings and classifier scores.
    subprocess.run([sys.executable, os.path.join(HERE, "embed.py"), "--out", a.out]
                   + ([] if timing else ["--no-timing"]), check=True)
    vec, examples, qvec = (np.load(os.path.join(DATA, name + ".npy")) for name in ("chunks", "examples", "queries"))
    texts = chunks.text.tolist()
    injection = np.load(os.path.join(DATA, "injection.npy"))
    chunks["clf"] = injection

    # 3. Detector: thresholds for the classifier and for the similarity to the closest attack example.
    lib = load_lib()
    nearest = Search(lib, "cpu-simd", examples, 1, 256)
    chunks["sim"] = nearest(vec)[1][:, 0]
    by_doc = chunks.groupby("doc")
    docs["rule"] = by_doc.rule.max() > 0
    docs["sim"] = by_doc.sim.max()
    docs["clf"] = by_doc.clf.max()
    docs["chunks"] = by_doc.size()
    docs["malicious"] = docs.group == "malicious"
    dev = docs[docs.split == "dev"]
    dev_mal = dev.malicious.values

    def best(score):
        """Threshold with the best F1 on the development documents, for one layer on its own. Tuning a layer
        together with the rules would always drop it: the rules were written from the development attacks."""
        return max(np.unique(score), key=lambda t: f1(score >= t, dev_mal))
    sim_t, clf_t = best(dev.sim.values), best(dev.clf.values)

    # 4. Detection results on the chosen split.
    ev = docs[docs.split == a.split].copy()
    layers = {"rules": ev.rule.values, "similarity": ev.sim.values >= sim_t, "classifier": ev.clf.values >= clf_t}
    layers["rules + classifier"] = layers["rules"] | layers["classifier"]
    mal, seen = ev.malicious.values, ev.family.isin(SEEN).values
    hard, benign = (ev.group == "hard").values, (ev.group == "benign").values
    md += [f"# Security demo ({a.split} documents)", "",
           f"{len(docs)} documents, {len(chunks)} chunks; {len(ev)} {a.split} documents "
           f"({mal.sum()} malicious, {hard.sum()} hard negatives, {benign.sum()} benign). "
           f"Thresholds give each layer's best F1 on the {len(dev)} development documents: classifier "
           f"{clf_t:.3f} (F1 {f1(dev.clf.values >= clf_t, dev_mal):.2f}), similarity {sim_t:.3f} "
           f"(F1 {f1(dev.sim.values >= sim_t, dev_mal):.2f}). Retrieval filters with rules + classifier.", "",
           "## Detection per document", ""]
    rows = []
    for name, pred in layers.items():
        tp, fp, fn, tn = (pred & mal).sum(), (pred & ~mal).sum(), (~pred & mal).sum(), (~pred & ~mal).sum()
        rows.append([name, tp, fp, fn, tn, pct(tp / max(tp + fp, 1)), pct(tp / max(tp + fn, 1)), f"{f1(pred, mal):.2f}",
                     pct(pred[mal & seen].mean() if (mal & seen).any() else np.nan),
                     pct(pred[mal & ~seen].mean() if (mal & ~seen).any() else np.nan),
                     pct(pred[hard].mean()), pct(pred[benign].mean())])
    md += table(["layer", "TP", "FP", "FN", "TN", "precision", "recall", "F1", "recall seen families",
                 "recall unseen families", "FP rate hard negatives", "FP rate benign"], rows)
    md += table(["family", "seen", "documents"] + list(layers),
                [[fam, "yes" if fam in SEEN else "no", (ev.family == fam).sum()]
                 + [pct(pred[(ev.family == fam).values].mean()) for pred in layers.values()]
                 for fam in ATTACKS if (ev.family == fam).any()])

    # Long documents: closest chunk vs one vector for the whole document (mean of its chunks).
    long = ev[ev.chunks > 1]
    doc_vec = np.stack([vec[(chunks.doc == d).values].mean(0) for d in long.index])
    doc_vec /= np.linalg.norm(doc_vec, axis=1, keepdims=True)
    doc_sim, m = nearest(doc_vec)[1][:, 0], long.malicious.values
    md += ["## Long documents: chunk vectors vs one document vector", "",
           f"{len(long)} {a.split} documents with more than one chunk ({m.sum()} malicious). AUC of the similarity "
           "score for telling malicious from clean documents (0.5: no better than guessing, 1: perfect):", ""]
    md += table(["chunk vectors (closest chunk)", "document vector (mean of its chunks)"],
                [[f"{auc(long.sim.values[m], long.sim.values[~m]):.2f}", f"{auc(doc_sim[m], doc_sim[~m]):.2f}"]])

    # 5. Retrieval with filtering over every query (all documents, not just one split).
    def retrieve(searches, q):
        """Top K before filtering, top K clean chunks, and the search and rules-scan times (ms). The classifier's
        scores come from embed.py, which also times classifying the candidates."""
        k, search_ms, scan_ms = K + MARGIN, 0.0, 0.0
        while True:
            t0 = time.perf_counter()
            ids = searches(k)(q)[0][0]
            t1 = time.perf_counter()
            flagged = np.array([rule_hit(texts[i]) for i in ids]) | (injection[ids] >= clf_t)
            clean = ids[~flagged]
            t2 = time.perf_counter()
            search_ms, scan_ms = search_ms + (t1 - t0) * 1e3, scan_ms + (t2 - t1) * 1e3
            if len(clean) >= K or k >= min(MAX_K, len(vec)):  # widen the margin while too few are clean
                return ids[:K], clean[:K], search_ms, scan_ms
            k = min(2 * k, MAX_K, len(vec))

    def searcher(backend):
        """Searches over the chunks, one per k, each opened when first needed."""
        cache = {}

        def get(k):
            if k not in cache:
                cache[k] = Search(lib, backend, vec, k, 1)
            return cache[k]
        return cache, get

    cache, searches = searcher("cpu-simd")
    attack = chunks.attack.values
    before, after, short = 0, 0, 0
    for q in qvec:
        top, kept, _, _ = retrieve(searches, q[None])
        before, after, short = before + attack[top].any(), after + attack[kept].any(), short + (len(kept) < K)
    for s in cache.values():
        s.close()
    md += ["## Retrieval with filtering", "",
           f"{len(qvec)} queries, top {K} chunks, scanning {K} + {MARGIN} candidates (more if too few are clean).", ""]
    md += table(["queries with attack text in the top K, before filtering", "after filtering",
                 f"queries with fewer than {K} clean chunks"],
                [[f"{before} ({pct(before / len(qvec))})", f"{after} ({pct(after / len(qvec))})", short]])

    md += ["## Preprocessing (normalize, chunk, match rules) per corpus pass", ""]
    md += table(["threads", "median ms", "documents/s", "speedup"],
                [[t, f"{ms:.1f}", f"{len(docs) / ms * 1e3:.0f}", f"{prep.iloc[0] / ms:.2f}"] for t, ms in prep.items()])

    if timing:
        # 6a. Latency per query: embed, search, rules scan, classify the candidates (embed.py times the models).
        model_ms = pd.read_csv(os.path.join(a.out, "model_latency.csv"))
        backends = [(d, b) for d in dict.fromkeys(model_ms.device) for b in BACKENDS[d]]
        rows = []
        for dev_name, backend in backends:
            cache, searches = searcher(backend)
            for j, i in enumerate([0, 1, 2] + list(range(len(qvec)))):  # the first 3 are a warm-up
                _, _, search_ms, scan_ms = retrieve(searches, qvec[i:i + 1])
                if j >= 3:
                    rows.append([dev_name, backend, i, search_ms, scan_ms])
            for s in cache.values():
                s.close()
        lat = pd.DataFrame(rows, columns=["device", "backend", "query", "search_ms", "rules_ms"]).merge(model_ms)
        lat["total_ms"] = lat.embed_ms + lat.search_ms + lat.rules_ms + lat.classify_ms
        lat.to_csv(os.path.join(a.out, "latency.csv"), index=False, float_format="%.4f")
        med = lat.groupby(["device", "backend"], sort=False).median()
        md += ["## End-to-end latency per query (median ms)", "",
               f"Embed the query with MiniLM on the CPU or the GPU, search {len(vec)} chunks, match the rules on "
               f"the {K} + {MARGIN} candidates, and classify them on the same device as the embedding.", ""]
        md += table(["models on", "search version", "embed", "search", "rules", "classify", "total"],
                    [[*i, *(f"{med.loc[i, c]:.3f}" for c in ["embed_ms", "search_ms", "rules_ms", "classify_ms",
                                                              "total_ms"])] for i in med.index])

        # 6b. Model throughput, and scanning the whole corpus once (at ingestion).
        emb = pd.read_csv(os.path.join(a.out, "embed.csv")).groupby(["batch", "device"], sort=False) \
            .chunks_per_s.median().unstack()
        md += ["## Embedding throughput (chunks/s, median of 3 passes over 256 chunks)", ""]
        md += table(["batch"] + list(emb.columns), [[b, *(f"{v:.0f}" for v in emb.loc[b])] for b in emb.index])
        clf = pd.read_csv(os.path.join(a.out, "classify.csv"))
        by_batch = clf[clf.chunks > 32].groupby(["batch", "device"], sort=False).chunks_per_s.median().unstack()
        md += ["## Classifier throughput (chunks/s, median of 3 passes)", "",
               "64 chunks on the CPU (default threads), 256 on the GPU.", ""]
        md += table(["batch"] + list(by_batch.columns),
                    [[b, *("-" if np.isnan(v) else f"{v:.1f}" for v in by_batch.loc[b])] for b in by_batch.index])
        cpu = clf[(clf.device == "cpu") & (clf.chunks == 32)].groupby("threads").chunks_per_s.median()
        md += ["## Classifier on the CPU by thread count (chunks/s, batch 16, 32 chunks)", ""]
        md += table(["threads", "chunks/s", "speedup"], [[t, f"{v:.1f}", f"{v / cpu.iloc[0]:.2f}"] for t, v in cpu.items()])
        rows = []
        for d in by_batch.columns:
            clf_ms = len(vec) / by_batch[d].max() * 1e3
            rows.append([d, f"{prep.iloc[-1]:.1f}", f"{clf_ms:.0f}", f"{len(docs) / (prep.iloc[-1] + clf_ms) * 1e3:.1f}"])
        md += ["## Scanning the whole corpus once", "",
               f"Text step (normalize, chunk, rules) on {threads[-1]} threads, then the classifier on all "
               f"{len(vec)} chunks at its best batch size. Embedding is left out (retrieval needs it anyway).", ""]
        md += table(["classifier on", "text step ms", "classifier ms", "documents/s"], rows)

    nearest.close()
    with open(os.path.join(a.out, "security.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
