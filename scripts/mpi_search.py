"""Distributed top-K search with MPI: each rank searches one shard of the corpus.

The corpus is split into contiguous shards, one per rank. Every rank reads
only its own shard, searches it with the chosen backend through
bin/libsearch.so (the same C++/CUDA code as search_cpu and search_gpu), and
sends its local top K to rank 0, which merges them into the final top K.
Any document in the overall top K is also in the top K of its own shard, so
the merged answer is exactly the single-process answer.

Each repetition is timed in three stages, with a barrier before each, so a
stage starts only once every rank has finished the previous one:
  local   searching the shards (the slowest rank sets the time)
  gather  collecting every rank's B x K candidates on rank 0
  merge   rank 0 picking the final top K from ranks x K candidates per query

Usage (same data arguments as the search programs):
    mpiexec -n 2 python scripts/mpi_search.py --backend cpu-openmp --threads 1 \\
        --corpus FILE --queries FILE --n N --d D --b B [--k 10]
        [--warmup 5] [--reps 20] [--out-ids FILE] [--out-scores FILE]

stdout (rank 0): one CSV header line, then one line per measured repetition.
GPU backends need a library built with nvcc; rank r uses GPU r modulo the
number of GPUs.
"""

import argparse
import ctypes
import os
import sys

import numpy as np
from mpi4py import MPI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_PATH = os.path.join(ROOT, "bin", "libsearch.so")

F32P = ctypes.POINTER(ctypes.c_float)
I32P = ctypes.POINTER(ctypes.c_int32)


def load_lib():
    """Load libsearch.so and declare its three functions (see src/search_lib.cpp)."""
    lib = ctypes.CDLL(LIB_PATH)
    lib.ls_open.restype = ctypes.c_void_p
    lib.ls_open.argtypes = [ctypes.c_char_p, F32P, ctypes.c_int64, ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.ls_search.restype = None
    lib.ls_search.argtypes = [ctypes.c_void_p, F32P, ctypes.c_int, I32P, F32P]
    lib.ls_close.restype = None
    lib.ls_close.argtypes = [ctypes.c_void_p]
    return lib


def merge(ids, scores, k):
    """Final top k per query from every rank's candidates (ranks x B x K).

    Order: higher score first, then lower ID, the same rule as the C++ code.
    Padding entries (ID -1, score -inf) sort last and are never chosen,
    because the ranks together always return at least k real candidates.
    """
    b = ids.shape[1]
    ids = ids.transpose(1, 0, 2).reshape(b, -1)
    scores = scores.transpose(1, 0, 2).reshape(b, -1)
    # lexsort sorts by the last key first: highest score, then lowest ID.
    order = np.lexsort((ids, -scores), axis=-1)[:, :k]
    return np.take_along_axis(ids, order, 1), np.take_along_axis(scores, order, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--backend", required=True)
    p.add_argument("--corpus", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--d", type=int, required=True)
    p.add_argument("--b", type=int, required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--threads", type=int, default=1, help="OpenMP threads per rank (cpu-openmp)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--out-ids")
    p.add_argument("--out-scores")
    a = p.parse_args()

    comm = MPI.COMM_WORLD
    rank, size = comm.rank, comm.size

    # Every rank runs the same checks on the same inputs, so they all stop
    # together; checks on a rank's own shard are combined with allreduce.
    def stop(message, code):
        if rank == 0:
            print(message, file=sys.stderr)
        sys.exit(code)

    if not 1 <= a.k <= a.n or a.reps < 1 or a.warmup < 0:
        stop("invalid --k, --reps or --warmup", 2)
    for path, rows in ((a.corpus, a.n), (a.queries, a.b)):
        if os.path.getsize(path) != rows * a.d * 4:
            stop(f"{path}: size does not match {rows} x {a.d} float32", 1)

    # This rank's shard: rows [first, last). Shard sizes differ by at most one.
    first, last = a.n * rank // size, a.n * (rank + 1) // size
    shard = np.fromfile(a.corpus, np.float32, count=(last - first) * a.d,
                        offset=first * a.d * 4).reshape(-1, a.d)
    queries = np.fromfile(a.queries, np.float32).reshape(a.b, a.d)

    # Same unit-length check as the search programs (the dot product is only
    # the cosine similarity for unit vectors).
    def non_unit(m):
        return int(np.sum(np.abs(np.linalg.norm(m.astype(np.float64), axis=1) - 1) > 1e-3))
    if comm.allreduce(non_unit(shard) + (non_unit(queries) if rank == 0 else 0)):
        stop("rows are not unit length", 1)

    # A shard can hold fewer than K documents (or none, when N < ranks), so
    # each rank asks for min(K, shard size) and pads the rest.
    local_k = min(a.k, last - first)
    lib = load_lib()
    handle = None
    if local_k > 0:
        handle = lib.ls_open(a.backend.encode(), shard.ctypes.data_as(F32P), last - first, a.d,
                             a.b, local_k, a.threads, rank)
    if not comm.allreduce(handle is not None or local_k == 0, op=MPI.LAND):
        stop(f"could not open backend {a.backend}", 2)

    out_ids = np.empty((a.b, local_k), np.int32)
    out_scores = np.empty((a.b, local_k), np.float32)
    send_ids = np.full((a.b, a.k), -1, np.int32)
    send_scores = np.full((a.b, a.k), -np.inf, np.float32)
    recv_ids = np.empty((size, a.b, a.k), np.int32) if rank == 0 else None
    recv_scores = np.empty((size, a.b, a.k), np.float32) if rank == 0 else None

    if rank == 0:
        print(f"backend {a.backend}, ranks {size}, threads per rank {a.threads}, "
              f"n {a.n}, d {a.d}, b {a.b}, k {a.k}", file=sys.stderr)
        print("backend,ranks,threads,n,d,b,k,rep,local_ms,gather_ms,merge_ms,search_ms")

    for rep in range(-a.warmup, a.reps):
        comm.Barrier()
        t0 = MPI.Wtime()
        if handle:
            lib.ls_search(handle, queries.ctypes.data_as(F32P), a.b,
                          out_ids.ctypes.data_as(I32P), out_scores.ctypes.data_as(F32P))
            send_ids[:, :local_k] = out_ids + first  # shard index -> corpus-wide ID
            send_scores[:, :local_k] = out_scores
        comm.Barrier()
        t1 = MPI.Wtime()
        comm.Gather(send_ids, recv_ids, root=0)
        comm.Gather(send_scores, recv_scores, root=0)
        t2 = MPI.Wtime()
        if rank == 0:
            ids, scores = merge(recv_ids, recv_scores, a.k)
            t3 = MPI.Wtime()
            if rep >= 0:
                print(f"{a.backend},{size},{a.threads},{a.n},{a.d},{a.b},{a.k},{rep},"
                      f"{(t1 - t0) * 1e3:.4f},{(t2 - t1) * 1e3:.4f},{(t3 - t2) * 1e3:.4f},"
                      f"{(t3 - t0) * 1e3:.4f}")

    if rank == 0:
        if a.out_ids:
            ids.tofile(a.out_ids)
        if a.out_scores:
            scores.tofile(a.out_scores)
    if handle:
        lib.ls_close(handle)


if __name__ == "__main__":
    main()
