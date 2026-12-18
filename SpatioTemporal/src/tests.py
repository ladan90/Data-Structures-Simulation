import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from structures1d import CDag1D        # noqa: E402
from structures2d import CDag2D        # noqa: E402
from prep_data import break_ties        # noqa: E402

rng = np.random.default_rng(2027)


# ====================================================================== reference code (independent)
def ref_nodes_1d(t, M, c):
    """All nodes of the 1D structure, from the definition: node = (level, frozenset of ranks)."""
    N = len(t)
    y = [0] + list(t[1:]) + [M]
    level_nodes = {(0, N)}                       # (lo, hi) of the nodes of the current level
    nodes, lvl = [], 0
    while level_nodes:
        nxt = set()
        for lo, hi in level_nodes:
            nodes.append((lvl, lo, hi, y[lo], y[hi]))
            r = hi - lo
            if r <= 1:
                continue
            h = -(-r // 2)
            d = r // (2 * (c - 1)) if c > 2 else 0
            kids = [(lo, lo + h), (lo + h, hi)] + [(lo + j * d, lo + j * d + h) for j in range(1, c - 1)]
            nxt.update(kids)
        level_nodes, lvl = nxt, lvl + 1
    return nodes


def ref_nodes_2d(P, dom, c):
    """All nodes of the 2D structure, from the definition: node = (level, rectangle, set of points)."""
    (lo0, hi0), (lo1, hi1) = dom
    level_nodes = {(lo0, hi0, lo1, hi1)}
    nodes, lvl = [], 0
    while level_nodes:
        nxt = set()
        for rect in level_nodes:
            a0, b0, a1, b1 = rect
            pts = [p for p in P if a0 <= p[0] < b0 and a1 <= p[1] < b1]
            nodes.append((lvl, rect, len(pts)))
            if len(pts) <= 1:
                continue
            dim = lvl % 2
            if len({p[dim] for p in pts}) < 2:
                dim = 1 - dim
            u = sorted({p[dim] for p in pts})
            r = len(u)
            h = -(-r // 2)
            d = r // (2 * (c - 1)) if c > 2 else 0
            spans = [(1, h), (h + 1, r)] + [(j * d + 1, j * d + h) for j in range(1, c - 1)]
            p_lo, p_hi = (a0, b0) if dim == 0 else (a1, b1)
            for g, hh in spans:                                    # ranks g..hh, 1-based
                left = p_lo if g == 1 else u[g - 1]
                right = p_hi if hh == r else u[hh]
                nxt.add((left, right, a1, b1) if dim == 0 else (a0, b0, left, right))
        level_nodes, lvl = nxt, lvl + 1
    return nodes


def ref_answer(containing):
    """containing = list of (level, size) of all nodes containing Q -> (min size, #candidates, candidate levels)."""
    m = min(s for _, s in containing)
    levels = [lv for lv, s in containing if s == m]
    return m, len(levels), set(levels)


# ====================================================================== tests
def test_1d_brute():
    n_q = 0
    for N in (16, 37, 64, 100, 128, 256):
        for kind in ("uniform", "clustered"):
            M = 5000
            if kind == "uniform":
                t = np.sort(rng.choice(M, N, replace=False))
            else:
                t = np.sort(np.concatenate([rng.choice(400, N // 2, replace=False),
                                            3000 + rng.choice(300, N - N // 2, replace=False)]))
            for c in (2, 3, 5, 9):
                ix, nodes = CDag1D(t, M, c), ref_nodes_1d(t, M, c)
                for _ in range(200):
                    s = rng.uniform(0.5, 0.4 * M)
                    x = rng.uniform(0, M - s)
                    cont = [(lv, hi - lo) for lv, lo, hi, a, b in nodes if a <= x and x + s <= b]
                    m, k, levels = ref_answer(cont)
                    lv, deep, size, ncand, visited, _ = ix.rand_exh_src(x, s, rng)
                    assert size == m and ncand == k and visited == len(cont) and lv in levels, (N, kind, c, x, s)
                    assert deep == max(levels)
                    if N & (N - 1) == 0:                                   # N a power of two: theory
                        assert ncand <= max(1, (c - 1) // 2) and len(levels) == 1
                        assert visited <= 1 + (c - 1) * lv
                    if c == 2:
                        assert ncand == 1 and ix.tree_src(x, s) == (lv, size)
                    n_q += 1
    print(f"[1D brute force] {n_q} queries: size, #candidates, #visited, level and deepest level all match the "
          f"definition. OK")


def test_2d_brute():
    n_q, multi_level = 0, 0
    for N in (16, 40, 64, 100):
        for kind in ("uniform", "clustered", "grid"):
            dom = ((0.0, 1.0), (0.0, 1.0))
            if kind == "uniform":
                P = rng.uniform(0, 1, (N, 2))
            elif kind == "clustered":
                P = np.concatenate([rng.uniform(0.1, 0.2, (N // 2, 2)), rng.uniform(0, 1, (N - N // 2, 2))])
            else:                                                          # many repeated coordinates
                P = np.unique(rng.integers(0, 6, (3 * N, 2)) / 6.0, axis=0)[:N]
            P = np.unique(P, axis=0)
            for c, T in ((2, 1), (3, 8), (5, 1), (5, 10**9), (9, 8)):        # T = cache threshold: no effect on answers
                ix = CDag2D(P[:, 0], P[:, 1], dom, c, cache_min_size=T, cache_max_mb=0.0005 if c == 9 else 2000)
                nodes = ref_nodes_2d([tuple(p) for p in P], dom, c)
                for _ in range(120):
                    s0, s1 = rng.uniform(0.01, 0.5, 2)
                    x0, x1 = rng.uniform(0, 1 - s0), rng.uniform(0, 1 - s1)
                    cont = [(lv, sz) for lv, (a0, b0, a1, b1), sz in nodes
                            if a0 <= x0 and x0 + s0 <= b0 and a1 <= x1 and x1 + s1 <= b1]
                    m, k, levels = ref_answer(cont)
                    lv, deep, size, ncand, visited, _ = ix.rand_exh_src(x0, x1, s0, s1, rng)
                    assert size == m and ncand == k and visited == len(cont) and lv in levels, (N, kind, c)
                    assert deep == max(levels)
                    multi_level += len(levels) > 1
                    if c == 2:
                        assert ncand == 1 and ix.tree_src(x0, x1, s0, s1) == (lv, size)
                    n_q += 1
    print(f"[2D brute force] {n_q} queries: size, #candidates, #visited, level and deepest level all match the "
          f"definition ({multi_level} queries had candidates on several levels). OK")


def test_pods_figure3():
    """test PODS Fig. 3: N = M = 16, c = 3. Q1 = [2,5): Tree [0,8), 3-DAG [2,6). Q2 = [12,15): both [12,16)."""
    t = np.arange(16)
    for c, q, want in ((2, (2, 3), (0, 8)), (3, (2, 3), (2, 6)), (2, (12, 3), (12, 16)), (3, (12, 3), (12, 16))):
        ix = CDag1D(t, 16, c)
        lv, _, size, ncand, _, _ = ix.rand_exh_src(*q, rng)
        x, s = q
        found = [ix.range((l, lo, hi)) for l, lo, hi, a, b in ref_nodes_1d(t, 16, c)
                 if l == lv and hi - lo == size and a <= x and x + s <= b]
        assert ncand == 1 and found == [want], (c, q, found)
    print("[PODS Fig. 3] Tree and 3-DAG return the ranges of the figure. OK")


def test_against_earlier_code():
    root = os.path.join(HERE, "..", "..")
    p1, p2 = os.path.join(root, "1D", "src"), os.path.join(root, "2D", "src")
    # load the earlier files under other names (they share names with ours)
    import importlib.util

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    done = []
    f1 = os.path.join(p1, "structures1d.py")
    if os.path.exists(f1):
        old = load(f1, "old_structures1d")
        M = 2_000_000
        t = np.sort(rng.choice(M, 1 << 12, replace=False))
        for c in (2, 3, 5):
            new, ref = CDag1D(t, M, c), old.RangeDag1D(t, M, c=c)
            for _ in range(2000):
                s = rng.uniform(10, 0.2 * M)
                x = rng.uniform(0, M - s)
                lv, _, size, _, visited, _ = new.rand_exh_src(x, s, rng)
                _, rlv, rsize, _, rvisited, _ = ref.dag_src(x, s, rule="minsize")
                assert (lv, size, visited) == (rlv, rsize, rvisited), (c, x, s)
        done.append("1D (2,000 queries x 3 structures)")
    f2 = os.path.join(p2, "structures.py")
    if os.path.exists(f2):
        old = load(f2, "old_structures2d")
        P = np.unique(np.concatenate([rng.uniform(0, 1, (3000, 2)), rng.normal(0.3, 0.02, (3000, 2)) % 1]), axis=0)
        dom = ((0.0, 1.0), (0.0, 1.0))
        for c in (3, 5):
            new, newtree = CDag2D(P[:, 0], P[:, 1], dom, c), CDag2D(P[:, 0], P[:, 1], dom, 2)
            ref = old.LazyCDag2D(P[:, 0], P[:, 1], domain=dom, c=c)
            for _ in range(500):
                s0, s1 = rng.uniform(0.005, 0.3, 2)
                x0, x1 = rng.uniform(0, 1 - s0), rng.uniform(0, 1 - s1)
                lv, deep, size, ncand, visited, _ = new.rand_exh_src(x0, x1, s0, s1, rng)
                _, rlv, rsize, rn, _, rvisited, _ = ref.dag_src(x0, x1, s0, s1)
                assert (deep, size, ncand, visited) == (rlv, rsize, rn, rvisited), (c, x0, x1, s0, s1)
                tlv, _, tsize, tn, _, _ = newtree.rand_exh_src(x0, x1, s0, s1, rng)
                _, rtlv, rtsize, _ = ref.tree_src(x0, x1, s0, s1)
                assert (tlv, tsize, tn) == (rtlv, rtsize, 1)
        done.append("2D (500 queries x 3 structures)")
    if done:
        print("[earlier code] identical answers to 1D/src and 2D/src: " + ", ".join(done) + ". OK")
    else:
        print("[earlier code] 1D/src or 2D/src not found, skipped")


def test_break_ties():
    """break_ties: values become distinct, different values keep their order, equal values are ordered by the
    other coordinate (composite order), and every shift is below half the smallest gap."""
    for _ in range(200):
        a = rng.integers(0, 30, 400) * 0.25 + 40.0                 # few distinct values: many ties
        b = rng.uniform(-8, -7, 400)
        out = break_ties(a, b)
        gap = np.diff(np.unique(a)).min()
        assert len(np.unique(out)) == len(out)
        assert np.all(out - a >= 0) and np.all(out - a < gap / 2)
        assert np.array_equal(np.argsort(out), np.lexsort((b, a)))    # = composite order (a, then b)
    a = rng.uniform(0, 1, 1000)
    assert np.array_equal(break_ties(a, a), a)                      # distinct values are not changed
    print("[break_ties] distinct values, composite (a, b) order, shifts < gap/2. OK")


def test_input_checks():
    """Invalid input is rejected instead of being silently accepted."""
    bad = [lambda: CDag1D([0.5, 1.5], 10, 3),                      # non-integer times
           lambda: CDag1D([3, 1], 10, 3),                          # not sorted
           lambda: CDag1D([1, 2], 10, 4),                          # c not 2 or 2^alpha + 1
           lambda: CDag1D(np.arange(8), 8, 3).rand_exh_src(5, 4, rng),          # query outside [0, M)
           lambda: CDag1D(np.arange(8), 8, 3).rand_exh_src(2, 0, rng),          # empty query
           lambda: CDag2D([0.1, 0.1], [0.2, 0.2], ((0, 1), (0, 1)), 3),         # repeated point
           lambda: CDag2D([0.1, 0.3], [0.2, 0.4], ((0, 1), (0, 1)), 3).rand_exh_src(0.9, 0.1, 0.2, 0.1, rng),
           lambda: CDag2D([0.1, 0.3], [0.2, 0.4], ((0, 1), (0, 1)), 2).tree_src(0.9, 0.1, 0.2, 0.1),
           lambda: CDag1D(np.arange(8), 8, 2).tree_src(7, 2)]
    for f in bad:
        try:
            f()
        except ValueError:
            continue
        raise AssertionError("invalid input was accepted")
    print(f"[input checks] {len(bad)} kinds of invalid input are rejected. OK")


if __name__ == "__main__":
    test_break_ties()
    test_input_checks()
    test_pods_figure3()
    test_1d_brute()
    test_2d_brute()
    test_against_earlier_code()
    print("ALL TESTS PASSED")