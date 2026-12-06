"""Generate a seeded synthetic corpus and query set of unit vectors.

Vectors are drawn from a standard normal distribution and L2-normalized,
which places them uniformly on the unit sphere. Output files are raw
row-major float32 with no header; the shape is recorded in a JSON file
next to them.

Example:
    python scripts/make_data.py --n 100000 --d 384 --b 64 --out data/n1e5_d384
"""

import argparse
import json
import os

import numpy as np

# Rows are generated in fixed-size chunks so large corpora don't need a
# float64 copy of the whole matrix in memory. The chunk size is part of the
# output definition: changing it changes the vectors for a given seed.
CHUNK_ROWS = 65536


def write_unit_vectors(path, rows, dim, rng):
    with open(path, "wb") as f:
        done = 0
        while done < rows:
            m = min(CHUNK_ROWS, rows - done)
            x = rng.standard_normal((m, dim))
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            x.astype(np.float32).tofile(f)
            done += m


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, required=True, help="corpus rows")
    p.add_argument("--d", type=int, required=True, help="dimension")
    p.add_argument("--b", type=int, required=True, help="query rows")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--out", required=True, help="output directory")
    a = p.parse_args()

    if min(a.n, a.d, a.b) < 1:
        p.error("n, d and b must be positive")

    os.makedirs(a.out, exist_ok=True)
    # Independent streams for corpus and queries, so changing b never
    # changes the corpus and vice versa.
    corpus_rng, query_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(a.seed).spawn(2))

    write_unit_vectors(os.path.join(a.out, "corpus.bin"), a.n, a.d, corpus_rng)
    write_unit_vectors(os.path.join(a.out, "queries.bin"), a.b, a.d, query_rng)

    meta = {"n": a.n, "d": a.d, "b": a.b, "seed": a.seed, "dtype": "float32", "layout": "row-major", "chunk_rows": CHUNK_ROWS}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    gb = (a.n + a.b) * a.d * 4 / 1e9
    print(f"wrote {a.out}: corpus {a.n}x{a.d}, queries {a.b}x{a.d}, {gb:.3f} GB")


if __name__ == "__main__":
    main()
