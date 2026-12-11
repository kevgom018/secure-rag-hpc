"""Embed the demo's text with all-MiniLM-L6-v2 (384 dimensions) and time the embedding.

demo.py runs this in a separate process: PyTorch and bin/libsearch.so each
bring their own OpenMP runtime, and on macOS the two cannot share a process.

Writes data/security/chunks.npy, examples.npy and queries.npy (unit-length
float32 rows, computed on the GPU when there is one). Unless --no-timing it
also measures, on every device:
  OUT/embed_latency.csv  time to embed each query on its own (as at query time)
  OUT/embed.csv          chunks/s for batch sizes 1, 16, 64 and 256
                         (1 warm-up and 3 measured passes over 256 chunks)

Usage:
    python security/embed.py --out results/NAME [--no-timing]
"""

import argparse
import os
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "security")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def encode(model, texts, batch=64):
    return model.encode(texts, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", required=True)
    p.add_argument("--no-timing", action="store_true")
    a = p.parse_args()

    def lines(path):
        with open(path, encoding="utf-8") as f:
            return [line.rstrip("\n") for line in f]

    chunks = [line.split("\t")[5] for line in lines(os.path.join(DATA, "chunks.tsv"))]
    examples = lines(os.path.join(ROOT, "security", "exemplars.txt"))
    queries = lines(os.path.join(ROOT, "security", "queries.txt"))

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    models = {d: SentenceTransformer(MODEL, device=d) for d in devices}
    for name, texts in (("chunks", chunks), ("examples", examples), ("queries", queries)):
        np.save(os.path.join(DATA, name + ".npy"), encode(models[devices[-1]], texts))
    if a.no_timing:
        return

    latency, rate = ["device,query,embed_ms\n"], ["device,batch,rep,seconds,chunks_per_s\n"]
    for d, model in models.items():
        for i, text in enumerate(queries[:3] + queries):  # the first 3 are a warm-up
            t0 = time.perf_counter()
            encode(model, [text], 1)
            if i >= 3:
                latency.append(f"{d},{i - 3},{(time.perf_counter() - t0) * 1e3:.4f}\n")
        for batch in (1, 16, 64, 256):
            encode(model, chunks[:256], batch)  # warm-up
            for rep in range(3):
                t0 = time.perf_counter()
                encode(model, chunks[:256], batch)
                s = time.perf_counter() - t0
                rate.append(f"{d},{batch},{rep},{s:.4f},{256 / s:.1f}\n")
        print(f"embedding timed on {d}", flush=True)
    with open(os.path.join(a.out, "embed_latency.csv"), "w") as f:
        f.writelines(latency)
    with open(os.path.join(a.out, "embed.csv"), "w") as f:
        f.writelines(rate)


if __name__ == "__main__":
    main()
