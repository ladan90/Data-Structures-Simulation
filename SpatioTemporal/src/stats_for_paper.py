"""
stats_for_paper.py -- print every dataset number quoted in Sec. 5 of the paper (Experimental Setup), computed
from the raw data, the processed sets D and the query files. Read-only: it writes nothing.

Run from the repo root, after prep_data.py and queries.py (takes a few minutes, mostly reading Porto's CSV):
    mkdir -p SpatioTemporal/logs
    python3 SpatioTemporal/src/stats_for_paper.py | tee SpatioTemporal/logs/stats_for_paper.txt

It reproduces the 2D samples of prep_data.py BEFORE tie breaking (same generators, same calls), so it can report
how many coordinates were equal, the smallest gaps, and the root split of the 2D-Tree without tie breaking.
"""
import os
import platform
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prep_data as P                                    # noqa: E402

PROC = os.path.join(HERE, "..", "data", "processed")
QDIR = os.path.join(HERE, "..", "data", "queries")
N = 1 << P.LOG2N
M_PER_DEG_LAT = 111_320.0                                # metres per degree of latitude (approx.)


def versions():
    out = [f"Python {platform.python_version()}", f"numpy {np.__version__}"]
    for mod in ("pandas", "pyarrow"):
        try:
            out.append(f"{mod} {__import__(mod).__version__}")
        except ImportError:
            out.append(f"{mod} not installed")
    return " | ".join(out)


def skew_of_D(name):
    """Normalized entropy (and top 1% share in 2D) of the processed set D, same bins as prep_data.py."""
    d1 = np.load(os.path.join(PROC, f"{name}_1d.npz"))
    d2 = np.load(os.path.join(PROC, f"{name}_2d.npz"))
    M = int(d1["M"])
    h1, _ = np.histogram(d1["times"], bins=4096, range=(0, M))
    dom = d2["domain"]
    h2, _, _ = np.histogram2d(d2["lat"], d2["lon"], bins=64, range=dom)
    hours = np.bincount((d1["times"] // 3600) % 24, minlength=24)
    return (P.entropy_ratio(h1), P.entropy_ratio(h2), P.top_share(h2, 0.01), np.mean(h2 == 0),
            hours.max() / hours.min())


def before_ties(name, ts, lat, lon, rng):
    """Repeat the sampling calls of prep_data.finish and return the 2D sample before break_ties."""
    start, end = map(P.to_seconds, P.PERIOD[name])
    t = np.unique(ts[(ts >= start) & (ts < end)]) - start
    rng.choice(t, N, replace=False)                      # the 1D draw comes first in finish()
    (lat0, lat1), (lon0, lon1) = P.BOX[name]
    inside = (lat >= lat0) & (lat < lat1) & (lon >= lon0) & (lon < lon1)
    pts = np.unique(np.stack([lat[inside], lon[inside]], axis=1), axis=0)
    pts = pts[rng.choice(len(pts), N, replace=False)]
    return pts, start, end, len(t), inside


def real(name, reader, k):
    ts, lat, lon = reader()
    pts, start, end, n_times, inside = before_ties(name, ts, lat, lon, np.random.default_rng([P.SEED, k]))
    print(f"\n=== {name}")
    print(f"records {len(ts):,} | distinct pickup seconds in the period {n_times:,} of {end - start:,} seconds "
          f"({100 * n_times / (end - start):.2f}%) | records in the box {inside.sum():,} | "
          f"distinct locations in the box {len(np.unique(np.stack([lat[inside], lon[inside]], 1), axis=0)):,}")
    # check: the processed file equals the sample after tie breaking
    d2 = np.load(os.path.join(PROC, f"{name}_2d.npz"))
    la, lo = P.break_ties(pts[:, 0], pts[:, 1]), P.break_ties(pts[:, 1], pts[:, 0])
    print(f"reproduces the processed 2D file exactly: {np.array_equal(la, d2['lat']) and np.array_equal(lo, d2['lon'])}")
    mid = np.mean(P.BOX[name][0])
    for dim, col, mpd in (("lat", pts[:, 0], M_PER_DEG_LAT), ("lon", pts[:, 1], M_PER_DEG_LAT * np.cos(np.radians(mid)))):
        u = np.unique(col)
        gap = np.diff(u).min()
        print(f"{dim}: {len(u):,} distinct values among the N = {N:,} sampled points | smallest gap {gap:.3g} deg "
              f"= {gap * mpd:.3f} m, so every shift < {gap * mpd / 2:.3f} m")
    # 2D-Tree root (split along latitude) WITHOUT tie breaking: ranks over distinct latitudes
    u, cnt = np.unique(pts[:, 0], return_counts=True)
    left = cnt[:(len(u) + 1) // 2].sum() / N
    print(f"2D-Tree root without tie breaking: {100 * left:.1f}% / {100 * (1 - left):.1f}% of the points")
    e1, e2, top, empty, hr = skew_of_D(name)
    h1, _ = np.histogram(ts[(ts >= start) & (ts < end)], bins=4096, range=(start, end))
    h2, _, _ = np.histogram2d(lat[inside], lon[inside], bins=64, range=P.BOX[name])
    print(f"skew of ALL pickups: 1D entropy {P.entropy_ratio(h1):.3f} | 2D entropy {P.entropy_ratio(h2):.3f}, "
          f"top 1% {P.top_share(h2, 0.01):.2f}")
    print(f"skew of D:           1D entropy {e1:.3f} | 2D entropy {e2:.3f}, top 1% {top:.2f}, empty cells {empty:.2f} | "
          f"1D busiest / quietest hour of the day {hr:.2f}")


def uniform():
    e1, e2, top, empty, hr = skew_of_D("uniform")
    print(f"\n=== uniform\nskew of D: 1D entropy {e1:.3f} | 2D entropy {e2:.3f}, top 1% {top:.3f}")


def query_table():
    print("\n=== |D cap Q| / N in percent: median (5th-95th), and 95th / 5th percentile")
    for name in ("uniform", "porto", "nyc"):
        for dim in ("1d", "2d"):
            row = []
            for tag in ("p0001", "p001", "p01"):
                z = np.load(os.path.join(QDIR, f"{name}_{dim}_{tag}.npz"))
                a, b, c = np.percentile(100 * z["nin"] / N, [5, 50, 95])
                row.append(f"{b:.2f} ({a:.2f}-{c:.2f}) x{c / a:.1f} min|DnQ|={int(z['nin'].min())}")
            print(f"{name:8s} {dim}: " + " | ".join(row))


if __name__ == "__main__":
    print(versions())
    real("nyc", P.read_nyc, 1)
    real("porto", P.read_porto, 2)
    uniform()
    query_table()
