"""
run_1d.py -- temporal (1D) experiments (Sec. 5 and 6 of the paper).

Run from the repo root (after prep_data.py and queries.py):
    python3 SpatioTemporal/src/run_1d.py                            # all datasets and sizes
    python3 SpatioTemporal/src/run_1d.py --datasets nyc --sizes p01  # one setting only

Indexes (structures1d.py): Tree = CDag1D(c=2),  3-DAG = CDag1D(c=3),  5-DAG = CDag1D(c=5).
Every query is answered by SRC-search (Algorithm 1 of the paper, randomized exhaustive SRC-search) with a seeded
random generator. For every query and index it records
    level (of the returned node), level_deep (deepest candidate; equal to level since N = 2^19), size = |D_v|,
    nin = |D cap Q|, fp = size - nin (false positives), acc = size / nin (accuracy A),
    ncand = |C(Q)| (candidates), entropy = log2(ncand), visited (search cost = nodes containing Q),
    tested (containment tests), time_us (search time in microseconds)
and saves them to SpatioTemporal/results/<dataset>_1d_<size>.npz as fields "<index>|<field>".
"""
import argparse
import os
import time

import numpy as np

from structures1d import CDag1D              # Tree, 3-DAG, 5-DAG (this folder)

HERE = os.path.dirname(os.path.abspath(__file__))

DATA = os.path.join(HERE, "..", "data", "processed")
QUERIES = os.path.join(HERE, "..", "data", "queries")
RESULTS = os.path.join(HERE, "..", "results")

STRUCTURES = {"Tree": 2, "3-DAG": 3, "5-DAG": 5}     # name -> c
DATASETS = ["uniform", "porto", "nyc"]
SIZES = ["p01", "p0001", "p001"]                              # 1%, 0.01%, 0.1%
SEED = 66                                            # seed of the random choice among the candidates


def run(dataset, size, structures, limit=None):
    d = np.load(os.path.join(DATA, f"{dataset}_1d.npz"))
    times, M = d["times"], int(d["M"])
    z = np.load(os.path.join(QUERIES, f"{dataset}_1d_{size}.npz"))
    Q, nin = z["queries"][:limit], z["nin"][:limit]
    print(f"{dataset} 1D {size}: N = {len(times):,}, {len(Q):,} queries, "
          f"median |D cap Q| = {int(np.median(nin)):,}", flush=True)
    rec = {"queries": Q, "nin": nin, "N": len(times), "M": M, "p": z["p"]}
    for s_i, (name, c) in enumerate(structures.items()):
        ix = CDag1D(times, M, c)
        rng = np.random.default_rng([SEED, DATASETS.index(dataset), SIZES.index(size), s_i])
        cols = {f: np.zeros(len(Q)) for f in ("level", "level_deep", "size", "ncand", "visited", "tested", "time_us")}
        t0 = time.time()
        for j, (x, s) in enumerate(Q):
            ts = time.perf_counter()
            r = ix.src_search(x, s, rng)
            cols["time_us"][j] = (time.perf_counter() - ts) * 1e6
            for f, v in zip(("level", "level_deep", "size", "ncand", "visited", "tested"), r):
                cols[f][j] = v
        cols["fp"] = cols["size"] - nin
        cols["acc"] = np.where(nin > 0, cols["size"] / np.maximum(nin, 1), np.nan)
        cols["entropy"] = np.log2(cols["ncand"])

        # checks: the answer must contain the query, and on the Tree it must be the node of tree_src_search
        assert (cols["fp"] >= 0).all(), f"{name}: an answer does not contain its query"
        if c == 2:
            for j in range(min(200, len(Q))):
                assert ix.tree_src_search(*Q[j]) == (cols["level"][j], cols["size"][j]), f"Tree: query {j} differs from tree_src_search"

        for f, v in cols.items():
            rec[f"{name}|{f}"] = v
        print(f"  {name:6s} A mean {np.nanmean(cols['acc']):6.2f} median {np.nanmedian(cols['acc']):5.2f} | "
              f"level {cols['level'].mean():5.2f} | visited {cols['visited'].mean():6.1f} | "
              f"H>0 on {100 * (cols['entropy'] > 0).mean():4.1f}% of queries, mean H {cols['entropy'].mean():.2f} | "
              f"{cols['time_us'].mean() / 1e3:.2f} ms/query ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"{dataset}_1d_{size}.npz")
    np.savez_compressed(out, **rec)
    print("  saved", os.path.normpath(out), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=DATASETS, choices=DATASETS)
    ap.add_argument("--sizes", nargs="*", default=SIZES, choices=SIZES)
    ap.add_argument("--limit", type=int, default=None, help="use only the first LIMIT queries (for slow settings)")
    a = ap.parse_args()
    for dataset in a.datasets:
        for size in a.sizes:
            run(dataset, size, STRUCTURES, a.limit)
