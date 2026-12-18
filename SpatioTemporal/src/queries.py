"""
queries.py -- make the query workloads (Sec. 5.2 of the paper). Run once, after prep_data.py.

Run from the repo root:
    python3 SpatioTemporal/src/queries.py

For every dataset (uniform, porto, nyc), dimension (1d, 2d) and relative size p (0.01%, 0.1%, 1%) it writes
SpatioTemporal/data/queries/<name>_<dim>_<size>.npz, size = p0001, p001, p01, with 10,000 queries.
All indexes are run on exactly these queries.

A query of relative size p:
    1D: an interval of length p * M (M = length of the time period),
    2D: a rectangle with the shape of the domain and area p * (area of the domain): sides sqrt(p) times those
        of the domain.
The center of every query is an element of D chosen uniformly at random; a query that would leave the domain is
shifted back inside, so every query contains its center and |D cap Q| >= 1. |D cap Q| is saved as "nin".
1D queries are rows (lo, length) = [lo, lo + length);
2D queries are rows (x0, x1, s0, s1) = [x0, x0 + s0) x [x1, x1 + s1), x = (lat, lon).
"""
import os
import time

import numpy as np

# ---------------------------------------------------------------- settings
# relative size p = share of the domain (length in 1D, area in 2D): 1%, 0.01%, 0.1% (one decade apart).
# Every size has its own seed, from its position in this dictionary.
SIZES = {"p01": 0.01, "p0001": 0.0001, "p001": 0.001}
Q = 10_000                               # queries per setting
SEED = 66
DATASETS = ["uniform", "porto", "nyc"]

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "processed")
OUT = os.path.join(HERE, "..", "data", "queries")


# ---------------------------------------------------------------- make queries
def queries_1d(rng, times, M, p, n):
    """Interval of length p*M around a random element, shifted to stay inside [0, M). Returns rows (lo, length)."""
    L = p * M
    centre = times[rng.integers(0, len(times), n)].astype(float)
    lo = np.clip(centre - L / 2, 0, M - L)
    return np.stack([lo, np.full(n, L)], axis=1)


def queries_2d(rng, lat, lon, dom, p, n):
    """Rectangle with area p * (box area) and the box's shape, around a random point, shifted to stay inside."""
    (a0, b0), (a1, b1) = dom
    s0, s1 = np.sqrt(p) * (b0 - a0), np.sqrt(p) * (b1 - a1)
    i = rng.integers(0, len(lat), n)
    x0 = np.clip(lat[i] - s0 / 2, a0, b0 - s0)
    x1 = np.clip(lon[i] - s1 / 2, a1, b1 - s1)
    return np.stack([x0, x1, np.full(n, s0), np.full(n, s1)], axis=1)


# ---------------------------------------------------------------- count |D cap Q|
def count_1d(times, q):
    """Elements inside each interval [lo, lo + length), by binary search in the sorted times (all queries at once)."""
    return np.searchsorted(times, q[:, 0] + q[:, 1], "left") - np.searchsorted(times, q[:, 0], "left")


def count_2d(lat, lon, q):
    """Points inside each rectangle: sort by lat once, then for each query check lon only in its lat slice."""
    order = np.argsort(lat, kind="stable")
    la, lo = lat[order], lon[order]
    out = np.empty(len(q), dtype=np.int64)
    for j, (x0, x1, s0, s1) in enumerate(q):
        i, k = np.searchsorted(la, x0, "left"), np.searchsorted(la, x0 + s0, "left")
        seg = lo[i:k]
        out[j] = ((seg >= x1) & (seg < x1 + s1)).sum()
    return out


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for d_i, name in enumerate(DATASETS):
        d1 = np.load(os.path.join(DATA, f"{name}_1d.npz"))
        d2 = np.load(os.path.join(DATA, f"{name}_2d.npz"))
        times, M = d1["times"], int(d1["M"])
        lat, lon, dom = d2["lat"], d2["lon"], d2["domain"]
        for s_i, (tag, p) in enumerate(SIZES.items()):
            t = time.time()
            # its own seeded generator per setting, so one setting can be remade alone with the same result
            q1 = queries_1d(np.random.default_rng([SEED, d_i, s_i, 1]), times, M, p, Q)
            q2 = queries_2d(np.random.default_rng([SEED, d_i, s_i, 2]), lat, lon, dom, p, Q)
            n1, n2 = count_1d(times, q1), count_2d(lat, lon, q2)          # |D cap Q| of every query
            np.savez_compressed(os.path.join(OUT, f"{name}_1d_{tag}.npz"), queries=q1, nin=n1, p=p, M=M)
            np.savez_compressed(os.path.join(OUT, f"{name}_2d_{tag}.npz"), queries=q2, nin=n2, p=p, domain=dom)

            # how many elements the queries hold, as a share of N: median and the 5%-95% range
            def share(x, N):
                a, b, c = np.percentile(100 * x / N, [5, 50, 95])
                return f"{b:6.2f}% ({a:.2f}-{c:.2f})"
            print(f"{name:8s} {tag}: elements inside, % of N, median (5%-95%): "
                  f"1D {share(n1, len(times))} | 2D {share(n2, len(lat))} | {time.time() - t:.0f} s")
    print("saved all query files in", os.path.normpath(OUT))
