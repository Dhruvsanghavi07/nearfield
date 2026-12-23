"""Recall vs. speed against hnswlib and FAISS: same graph parameters, same queries, one search thread.

    python bench/run.py fashion words --json bench/results.json
"""
import argparse
import json
import os
import platform
import time
from functools import partial

import faiss
import hnswlib
import nearfield
import numpy as np
from datasets import DATASETS

M, EFC, K = 16, 200, 10
EFS = [10, 20, 40, 80, 160, 320, 640]


def best_qps(fn, n, repeats=5):
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t)
    return n / min(times), out


def recall(got, truth):
    return float(np.mean([len(np.intersect1d(a, b)) / K for a, b in zip(got, truth)]))


def engines(metric, threads):
    def nf(storage, reorder=True):
        def build(x):
            ix = nearfield.Index(x.shape[1], metric=metric, storage=storage, M=M, ef_construction=EFC)
            ix.add(x, threads=threads)
            if reorder:
                ix.reorder()
            return (lambda q, ef: ix.search(q, K, ef, threads=1)[0]), ix.memory_bytes
        return build

    def hl(x):
        ix = hnswlib.Index(space=metric, dim=x.shape[1])
        ix.init_index(max_elements=len(x), M=M, ef_construction=EFC, random_seed=42)
        ix.add_items(x, num_threads=threads)

        def search(q, ef):
            ix.set_ef(max(ef, K))
            return ix.knn_query(q, k=K, num_threads=1)[0]
        return search, None

    def fa(eight_bit):
        def build(x):
            faiss.omp_set_num_threads(threads)
            # FAISS was about 3.5x slower to build in 8-bit mode at 300 dimensions than at 304,
            # so zero-pad to a multiple of 16. Zeros do not change any distance.
            pad = -x.shape[1] % 16 if eight_bit else 0
            x = np.pad(x, ((0, 0), (0, pad)))
            if eight_bit:
                ix = faiss.IndexHNSWSQ(x.shape[1], faiss.ScalarQuantizer.QT_8bit, M)
            else:
                ix = faiss.IndexHNSWFlat(x.shape[1], M)
            ix.hnsw.efConstruction = EFC
            ix.train(x)
            ix.add(x)

            def search(q, ef):
                faiss.omp_set_num_threads(1)
                ix.hnsw.efSearch = ef
                return ix.search(np.pad(q, ((0, 0), (0, pad))), K)[1]
            return search, None
        return build

    return {"nearfield": nf("f32"), "nearfield, no reorder": nf("f32", False), "nearfield u8": nf("u8"),
            "hnswlib": hl, "faiss HNSWFlat": fa(False), "faiss HNSWSQ 8-bit": fa(True)}


def qps_at(points, target):
    """Queries/s at a recall level, interpolated between measured points."""
    pts = sorted(points, key=lambda p: p["recall"])
    for a, b in zip(pts, pts[1:]):
        if a["recall"] <= target <= b["recall"] and b["recall"] > a["recall"]:
            w = (target - a["recall"]) / (b["recall"] - a["recall"])
            return float(np.exp((1 - w) * np.log(a["qps"]) + w * np.log(b["qps"])))
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="+", choices=DATASETS)
    ap.add_argument("--threads", type=int, default=os.cpu_count(), help="build threads")
    ap.add_argument("--engines", nargs="+", help="run only these engines")
    ap.add_argument("--json")
    a = ap.parse_args()
    report = {"cpu": platform.processor(), "kernel": nearfield.Index(4).kernel, "build_threads": a.threads,
              "M": M, "ef_construction": EFC, "k": K, "datasets": {}}
    for name in a.datasets:
        x, q, metric = DATASETS[name]()
        q = q[:1000]
        if metric == "cosine":  # every engine gets unit vectors, so FAISS L2 ranks identically
            x = x / np.linalg.norm(x, axis=1, keepdims=True)
            q = q / np.linalg.norm(q, axis=1, keepdims=True)
        flat = faiss.IndexFlatL2(x.shape[1])
        flat.add(x)
        faiss.omp_set_num_threads(1)
        exact_qps, truth = best_qps(partial(flat.search, q, K), len(q), 2)
        truth = truth[1]
        out = {"n": len(x), "dim": x.shape[1], "metric": metric, "faiss_exact_qps": exact_qps, "engines": {}}
        print(f"\n{name}: {len(x):,} x {x.shape[1]}, exact scan {exact_qps:,.0f} q/s")
        for eng, build in engines(metric, a.threads).items():
            if a.engines and eng not in a.engines:
                continue
            t = time.perf_counter()
            search, mem = build(x)
            secs = time.perf_counter() - t
            pts = []
            for ef in EFS:
                qps, got = best_qps(partial(search, q, ef), len(q))
                pts.append({"ef": ef, "recall": recall(got, truth), "qps": qps})
            row = {"build_seconds": secs, "memory_bytes": mem, "points": pts,
                   "qps_at_0.95": qps_at(pts, 0.95), "qps_at_0.99": qps_at(pts, 0.99)}
            out["engines"][eng] = row
            show = " ".join(f"{p['recall']:.3f}@{p['qps']:,.0f}" for p in pts)
            print(f"  {eng:22s} build {secs:6.1f}s mem {(mem or 0) / 1e6:6.0f}MB  {show}", flush=True)
        report["datasets"][name] = out
    if a.json:
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
