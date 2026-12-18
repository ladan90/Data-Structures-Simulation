"""
prep_data.py -- download (NYC) and prepare the three datasets (Sec. 5.1 of the paper).

Run from the repo root:
    python3 SpatioTemporal/src/prep_data.py nyc-download     # ~395 MB from Azure Open Datasets, once
    python3 SpatioTemporal/src/prep_data.py all              # NYC + Porto + uniform -> data/processed/
Porto: put train.csv of the ECML/PKDD 2015 taxi data (UCI, doi:10.24432/C55W25) in SpatioTemporal/data/raw/porto/.

For each dataset it writes two files to SpatioTemporal/data/processed/:
    <name>_1d.npz : times  = sorted distinct pickup times (integer seconds from the start of the period), M
    <name>_2d.npz : lat, lon = distinct pickup locations, domain = ((lat_lo, lat_hi), (lon_lo, lon_hi))
Each file holds the set D of N = 2^LOG2N elements, drawn uniformly at random (fixed seed) from all distinct values.
In 2D, equal coordinates (GPS values have limited precision) are made distinct by the composite order of
de Berg et al. (Sec. 5.5), with shifts smaller than half of the smallest gap between distinct coordinates.
It also prints dataset statistics (records, distinct values, skew of all pickups); stats_for_paper.py prints
every number quoted in the paper.
"""
import argparse
import csv
import os
import re
import sys
import urllib.request

import numpy as np

# ---------------------------------------------------------------- settings
LOG2N = 19                      # N = 2^19 = 524,288 elements per dataset and dimension
SEED = 66                       # fixed seed: the same sample every run

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "..", "data", "processed")

# 2D domain = a fixed city box; 1D domain = the full period of the data
BOX = {"nyc": ((40.48, 40.92), (-74.27, -73.68)),
       "porto": ((41.0, 41.3), (-8.75, -8.45))}
PERIOD = {"nyc": ("2015-01-01", "2015-02-01"),
          "porto": ("2013-07-01", "2014-07-01")}

AZURE = "https://azureopendatastorage.blob.core.windows.net/nyctlc"
NYC_PREFIX = "yellow/puYear=2015/puMonth=1/"


def to_seconds(day):
    return int(np.datetime64(day).astype("datetime64[s]").astype(np.int64))


# ---------------------------------------------------------------- download NYC
def nyc_download():
    """NYC Yellow Taxi Jan 2015 WITH GPS columns (startLat, startLon): Azure Open Datasets mirror of the TLC data."""
    folder = os.path.join(RAW, "nyc")
    os.makedirs(folder, exist_ok=True)
    listing = urllib.request.urlopen(f"{AZURE}?restype=container&comp=list&prefix={NYC_PREFIX}").read().decode()
    urls = [u for u in re.findall(r"<Url>([^<]+)</Url>", listing) if u.endswith(".parquet")]
    print(f"{len(urls)} parquet parts to download")
    for i, u in enumerate(urls):
        dest = os.path.join(folder, f"part{i:02d}.parquet")
        if not os.path.exists(dest):
            urllib.request.urlretrieve(u, dest)
        print(f"  {i + 1}/{len(urls)} done")


# ---------------------------------------------------------------- readers
def read_nyc():
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder = os.path.join(RAW, "nyc")
    files = sorted(f for f in os.listdir(folder) if f.endswith(".parquet"))
    table = pa.concat_tables([pq.read_table(os.path.join(folder, f),
                                            columns=["tpepPickupDateTime", "startLat", "startLon"]) for f in files])
    ts = table.column(0).to_numpy().astype("datetime64[s]").astype(np.int64)
    lat = table.column(1).to_numpy(zero_copy_only=False).astype(float)
    lon = table.column(2).to_numpy(zero_copy_only=False).astype(float)
    return ts, lat, lon


def read_porto():
    """Pickup = TIMESTAMP and the first point of POLYLINE ([[lon, lat], ...]). Trips with no GPS point keep their time only."""
    csv.field_size_limit(sys.maxsize)
    first_point = re.compile(r"\[\[(-?[\d.]+),(-?[\d.]+)\]")
    ts, lat, lon = [], [], []
    with open(os.path.join(RAW, "porto", "train.csv")) as f:
        reader = csv.reader(f)
        header = next(reader)
        i_time, i_poly = header.index("TIMESTAMP"), header.index("POLYLINE")
        for row in reader:
            ts.append(int(row[i_time]))
            m = first_point.match(row[i_poly])
            if m:
                lon.append(float(m.group(1))); lat.append(float(m.group(2)))
            else:
                lon.append(np.nan); lat.append(np.nan)
    return np.array(ts), np.array(lat), np.array(lon)


# ---------------------------------------------------------------- skew statistics
def entropy_ratio(counts):
    """Normalized entropy H / H_max of a histogram: 1 = perfectly uniform, lower = more skewed."""
    c = counts.ravel()
    p = c[c > 0] / c.sum()
    return float(-(p * np.log2(p)).sum() / np.log2(c.size))


def top_share(counts, frac):
    """Share of the counts that fall in the busiest `frac` of the cells."""
    c = np.sort(counts.ravel())[::-1]
    return float(c[:max(1, int(frac * c.size))].sum() / c.sum())


# ---------------------------------------------------------------- ties between coordinates
def break_ties(a, b):
    """Make the values of coordinate a distinct without changing their order (de Berg et al., Computational
    Geometry, Sec. 5.5, composite numbers): points with the same a are ordered by b and moved apart by less than
    half of the smallest gap between distinct values of a, so different values keep their order."""
    u = np.unique(a)
    if len(u) == len(a):
        return a.copy()                                   # already distinct (e.g. the uniform data)
    gap = np.diff(u).min()
    order = np.lexsort((b, a))                            # by a, ties by b
    sa = a[order]
    first = np.r_[True, sa[1:] != sa[:-1]]                # start of each group of equal a
    start = np.maximum.accumulate(np.where(first, np.arange(len(sa)), 0))
    k = np.arange(len(sa)) - start                        # position inside the group: 0, 1, ...
    size = np.bincount(np.cumsum(first) - 1)[np.cumsum(first) - 1]
    out = np.empty_like(a)
    out[order] = sa + 0.5 * gap * k / size                # shift in [0, gap/2)
    assert len(np.unique(out)) == len(out)
    return out


# ---------------------------------------------------------------- sample and save
def finish(name, ts, lat, lon, rng):
    n = 1 << LOG2N
    os.makedirs(OUT, exist_ok=True)
    start, end = map(to_seconds, PERIOD[name])

    # 1D: distinct pickup times inside the period, then a random sample of n
    t = np.unique(ts[(ts >= start) & (ts < end)]) - start
    assert len(t) >= n, f"{name}: only {len(t)} distinct times"
    times = np.sort(rng.choice(t, n, replace=False))
    np.savez_compressed(os.path.join(OUT, f"{name}_1d.npz"), times=times.astype(np.int64), M=end - start, N=n)

    # 2D: distinct pickup locations inside the city box, then a random sample of n
    (lat0, lat1), (lon0, lon1) = BOX[name]
    inside = (lat >= lat0) & (lat < lat1) & (lon >= lon0) & (lon < lon1)
    pts = np.unique(np.stack([lat[inside], lon[inside]], axis=1), axis=0)
    assert len(pts) >= n, f"{name}: only {len(pts)} distinct locations"
    pts = pts[rng.choice(len(pts), n, replace=False)]
    # GPS coordinates are rounded, so many points share a latitude or a longitude. Like the kd-tree literature
    # (points in general position), we make every coordinate distinct; then every median split is exact.
    la, lo = break_ties(pts[:, 0], pts[:, 1]), break_ties(pts[:, 1], pts[:, 0])
    assert lat0 <= la.min() and la.max() < lat1 and lon0 <= lo.min() and lo.max() < lon1
    pts = np.stack([la, lo], axis=1)
    np.savez_compressed(os.path.join(OUT, f"{name}_2d.npz"), lat=pts[:, 0], lon=pts[:, 1],
                        domain=np.array(BOX[name]), N=n)

    # statistics for the datasets table of the paper
    h1, _ = np.histogram(ts[(ts >= start) & (ts < end)], bins=4096, range=(start, end))
    h2, _, _ = np.histogram2d(lat[inside], lon[inside], bins=64, range=BOX[name])
    print(f"{name}: {len(ts):,} records | distinct times {len(t):,} | records in box {inside.sum():,} | "
          f"distinct locations {len(np.unique(np.stack([lat[inside], lon[inside]], 1), axis=0)):,}")
    print(f"   time skew: entropy {entropy_ratio(h1):.3f} | "
          f"space skew: entropy {entropy_ratio(h2):.3f}, empty cells {np.mean(h2 == 0):.2f}, "
          f"busiest 1% of cells {top_share(h2, 0.01):.2f}, busiest 10% {top_share(h2, 0.10):.2f}")
    print(f"   saved {name}_1d.npz and {name}_2d.npz with N = {n:,}")


def synthetic(rng):
    """Uniform reference: n distinct times over the NYC month, n points in the NYC box."""
    n = 1 << LOG2N
    os.makedirs(OUT, exist_ok=True)
    start, end = map(to_seconds, PERIOD["nyc"])
    times = np.sort(rng.choice(end - start, n, replace=False))
    np.savez_compressed(os.path.join(OUT, "uniform_1d.npz"), times=times.astype(np.int64), M=end - start, N=n)
    (lat0, lat1), (lon0, lon1) = BOX["nyc"]
    np.savez_compressed(os.path.join(OUT, "uniform_2d.npz"), lat=rng.uniform(lat0, lat1, n),
                        lon=rng.uniform(lon0, lon1, n), domain=np.array(BOX["nyc"]), N=n)
    print(f"uniform: saved uniform_1d.npz and uniform_2d.npz with N = {n:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["nyc-download", "nyc", "porto", "synthetic", "all"])
    what = ap.parse_args().what
    # one generator per dataset, so "porto" alone gives the same sample as "all"
    if what == "nyc-download":
        nyc_download()
    if what in ("nyc", "all"):
        finish("nyc", *read_nyc(), np.random.default_rng([SEED, 1]))
    if what in ("porto", "all"):
        finish("porto", *read_porto(), np.random.default_rng([SEED, 2]))
    if what in ("synthetic", "all"):
        synthetic(np.random.default_rng([SEED, 3]))
