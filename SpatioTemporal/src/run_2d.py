import argparse
import os
import time

import numpy as np

from structures2d import CDag2D              # 2D-Tree, 3-2D-DAG, 5-2D-DAG (this folder)

HERE = os.path.dirname(os.path.abspath(__file__))

DATA = os.path.join(HERE, "..", "data", "processed")
QUERIES = os.path.join(HERE, "..", "data", "queries")
RESULTS = os.path.join(HERE, "..", "results")

STRUCTURES = {"2D-Tree": 2, "3-2D-DAG": 3, "5-2D-DAG": 5}     # name -> c
DATASETS = ["uniform", "porto", "nyc"]
SIZES = ["p01", "p0001", "p001"]                              # 1%, 0.01%, 0.1%
SEED = 66                                                      # seed of the random choice among the candidates
FIELDS = ("level", "level_deep", "size", "ncand", "visited", "tested")


def run(dataset, size, structures, limit=None):
    d = np.load(os.path.join(DATA, f"{dataset}_2d.npz"))
    lat, lon = d["lat"], d["lon"]
    dom = tuple(map(tuple, d["domain"]))
    z = np.load(os.path.join(QUERIES, f"{dataset}_2d_{size}.npz"))
    Q, nin = z["queries"][:limit], z["nin"][:limit]
    print(f"{dataset} 2D {size}: N = {len(lat):,}, {len(Q):,} queries, "
          f"median |D cap Q| = {int(np.median(nin)):,}", flush=True)
    rec = {"queries": Q, "nin": nin, "N": len(lat), "domain": d["domain"], "p": z["p"]}
    tree_sizes = None
    for s_i, (name, c) in enumerate(structures.items()):
        t0 = time.time()
        ix = CDag2D(lat, lon, dom, c)
        rng = np.random.default_rng([SEED, DATASETS.index(dataset), SIZES.index(size), s_i, 2])
        cols = {f: np.zeros(len(Q)) for f in FIELDS + ("time_us",)}
        for j, q in enumerate(Q):
            ts = time.perf_counter()
            r = ix.rand_exh_src(*q, rng)
            cols["time_us"][j] = (time.perf_counter() - ts) * 1e6
            for f, v in zip(FIELDS, r):
                cols[f][j] = v
        cols["fp"] = cols["size"] - nin
        cols["ar"] = np.where(nin > 0, cols["size"] / np.maximum(nin, 1), np.nan)
        cols["entropy"] = np.log2(cols["ncand"])

        # checks: every answer contains its query; the 2D-Tree answer is the node of tree_src;
        # a DAG never answers worse than the 2D-Tree (the 2D-Tree is embedded in every c-2D-DAG, EDBT Sec. 2.1)
        assert (cols["fp"] >= 0).all(), f"{name}: an answer does not contain its query"
        if c == 2:
            assert (cols["ncand"] == 1).all(), "2D-Tree: more than one candidate"
            for j in range(min(200, len(Q))):
                assert ix.tree_src(*Q[j]) == (cols["level"][j], cols["size"][j]), f"2D-Tree: query {j} differs from tree_src"
            tree_sizes = cols["size"]
        elif tree_sizes is not None:
            assert (cols["size"] <= tree_sizes).all(), f"{name}: worse than the 2D-Tree on some query"

        for f, v in cols.items():
            rec[f"{name}|{f}"] = v
        print(f"  {name:8s} AR mean {np.nanmean(cols['ar']):6.2f} median {np.nanmedian(cols['ar']):5.2f} | "
              f"level {cols['level_deep'].mean():5.2f} | visited {cols['visited'].mean():6.1f} | "
              f"H>0 on {100 * (cols['entropy'] > 0).mean():4.1f}% of queries, mean H {cols['entropy'].mean():.2f} | "
              f"{cols['time_us'].mean() / 1e3:.2f} ms/query ({time.time() - t0:.0f} s)", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    out = os.path.join(RESULTS, f"{dataset}_2d_{size}.npz")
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