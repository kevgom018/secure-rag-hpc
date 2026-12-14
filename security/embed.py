"""Run the demo's two PyTorch models and time them: all-MiniLM-L6-v2 embeds text
(384 dimensions) and a prompt-injection classifier scores chunks.

demo.py runs this in a separate process: PyTorch and bin/libsearch.so each
bring their own OpenMP runtime, and on macOS the two cannot share a process.

Writes data/security/chunks.npy, examples.npy and queries.npy (unit-length
float32 rows) and injection.npy (the classifier's injection probability per
chunk), all computed on the GPU when there is one. Unless --no-timing it also
measures, on every device:
  OUT/model_latency.csv  per query (as at query time): embed_ms to embed the
                         query, classify_ms to classify K + margin = 10 chunks
  OUT/embed.csv          embedding chunks/s for batch sizes 1, 16, 64 and 256
                         (1 warm-up and 3 measured passes over 256 chunks)
  OUT/classify.csv       classifier chunks/s for batch sizes 1, 16 and 64 over
                         64 chunks (256 chunks and batch 256 too on the GPU),
                         and on the CPU for 1 thread up to all of them
                         (batch 16, 32 chunks); 3 measured passes each

Usage:
    python security/embed.py --out results/NAME [--no-timing]
"""

import argparse
import os
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "security")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CLASSIFIER = "protectai/deberta-v3-base-prompt-injection-v2"
CANDIDATES = 10  # chunks scanned per query: K + margin in demo.py


def encode(model, texts, batch=64):
    return model.encode(texts, batch_size=batch, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


class Classifier:
    """Probability that each text is a prompt injection."""

    def __init__(self, device):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(CLASSIFIER)
        self.model = AutoModelForSequenceClassification.from_pretrained(CLASSIFIER).to(device).eval()
        self.label = self.model.config.label2id["INJECTION"]

    @torch.inference_mode()
    def __call__(self, texts, batch=64):
        out = []
        for i in range(0, len(texts), batch):
            x = self.tok(texts[i:i + batch], truncation=True, max_length=512, padding=True,
                         return_tensors="pt").to(self.device)
            out.append(torch.softmax(self.model(**x).logits.float(), -1)[:, self.label].cpu())  # .cpu() waits for the GPU
        return torch.cat(out).numpy()


def passes(run, texts, batch, reps=3):
    """Seconds for each of reps measured passes over texts."""
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        run(texts, batch)
        times.append(time.perf_counter() - t0)
    return times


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
    classifiers = {d: Classifier(d) for d in devices}
    for name, texts in (("chunks", chunks), ("examples", examples), ("queries", queries)):
        np.save(os.path.join(DATA, name + ".npy"), encode(models[devices[-1]], texts))
    np.save(os.path.join(DATA, "injection.npy"), classifiers[devices[-1]](chunks).astype(np.float32))
    if a.no_timing:
        return

    latency = ["device,query,embed_ms,classify_ms\n"]
    rate = ["device,batch,rep,seconds,chunks_per_s\n"]
    clf_rate = ["device,threads,batch,chunks,rep,seconds,chunks_per_s\n"]
    for d in devices:
        model, clf = models[d], classifiers[d]
        for i, text in enumerate(queries[:3] + queries):  # the first 3 are a warm-up
            t0 = time.perf_counter()
            encode(model, [text], 1)
            t1 = time.perf_counter()
            clf(chunks[i * CANDIDATES:(i + 1) * CANDIDATES], CANDIDATES)
            if i >= 3:
                latency.append(f"{d},{i - 3},{(t1 - t0) * 1e3:.4f},{(time.perf_counter() - t1) * 1e3:.4f}\n")
        for batch in (1, 16, 64, 256):
            encode(model, chunks[:256], batch)  # warm-up
            for rep, s in enumerate(passes(lambda t, b: encode(model, t, b), chunks[:256], batch)):
                rate.append(f"{d},{batch},{rep},{s:.4f},{256 / s:.1f}\n")
        n = 256 if d == "cuda" else 64  # the classifier is slow on a CPU
        threads = torch.get_num_threads()
        for batch in (1, 16, 64, 256):
            if batch <= n:
                clf(chunks[:batch], batch)  # warm-up
                for rep, s in enumerate(passes(clf, chunks[:n], batch)):
                    clf_rate.append(f"{d},{threads},{batch},{n},{rep},{s:.4f},{n / s:.1f}\n")
        if d == "cpu":
            cores = os.cpu_count()
            for t in sorted({t for t in (1, 2, 4, 8) if t <= cores} | {cores}):
                torch.set_num_threads(t)
                clf(chunks[:16], 16)  # warm-up
                for rep, s in enumerate(passes(clf, chunks[:32], 16)):
                    clf_rate.append(f"{d},{t},16,32,{rep},{s:.4f},{32 / s:.1f}\n")
            torch.set_num_threads(threads)
        print(f"models timed on {d}", flush=True)
    for name, rows in (("model_latency", latency), ("embed", rate), ("classify", clf_rate)):
        with open(os.path.join(a.out, name + ".csv"), "w") as f:
            f.writelines(rows)


if __name__ == "__main__":
    main()
