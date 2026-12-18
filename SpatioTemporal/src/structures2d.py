"""
structures2d.py -- the spatial (2D) indexes and SRC-search on them (Sec. 3 and 4 of the paper).

    2D-Tree   = CDag2D(lat, lon, domain, c=2)     kd-tree with median splits, alternating dimensions
    3-2D-DAG  = CDag2D(lat, lon, domain, c=3)
    5-2D-DAG  = CDag2D(lat, lon, domain, c=5)

Definitions:
  * D = a set of N distinct points (lat, lon) in the domain [lo0, hi0) x [lo1, hi1); dimension 0 = lat, 1 = lon.
    After prep_data.py, all latitudes are distinct and all longitudes are distinct.
  * Every node v has a canonical range range_v, a half-open rectangle, and holds D_v = D cap range_v. The root's
    range is the domain. Levels: root = 0, every edge goes from level l to level l + 1.
  * v is a leaf iff |D_v| <= 1. Otherwise its split dimension is l mod 2 (lat at even levels, lon at odd levels);
    if D_v has a single coordinate along it (impossible after prep_data.py), the other dimension is used.
  * Let u_1 < ... < u_r (r >= 2) be the distinct coordinates of D_v along the split dimension. A child spanning
    the ranks g..h keeps the parent's side along the other dimension, and has side [u_g, u_{h+1}) along the
    split dimension, where the left (right) end is the parent's if g = 1 (h = r).
  * Children, with delta_v = floor(r / (2(c-1))):
        w_1      = ranks 1 .. ceil(r/2)                                            (2D-Tree child)
        w_{j+1}  = ceil(r/2) ranks starting at rank j*delta_v + 1,  j = 1..c-2     (augmented children)
        w_c      = ranks ceil(r/2)+1 .. r                                          (2D-Tree child)
    c = 2 gives the 2D-Tree; c = 2^alpha + 1 gives the c-2D-DAG.
  * Nodes at the same level with the same rectangle are one node. A node is stored as the tuple
    (level, a0, b0, a1, b1) = its level and its rectangle [a0, b0) x [a1, b1).
Implementation: the index is computed on demand during the search (the c-2D-DAG of N = 2^19 points has far too
many nodes to store). The elements and children of large nodes are cached, which changes only the speed, never
the answers (tests.py checks several cache thresholds).
SRC-search (Algorithm 1 of the paper, randomized exhaustive SRC-search):
  * every node whose range contains Q is visited once;
  * the candidates are the visited nodes of minimum |D_v|; one of them is returned uniformly at random.
    Entropy of the returned node = log2(number of candidates).  Search cost = number of visited nodes.
  * With N a power of two and distinct coordinates, all candidates lie on one level; the search also reports
    the level of a deepest candidate (level_deep), which then equals the returned level.
A query is Q = [x0, x0 + s0) x [x1, x1 + s1); Q is inside range_v iff a0 <= x0, x0 + s0 <= b0, a1 <= x1, x1 + s1 <= b1.
"""
import numpy as np


class CDag2D:
    def __init__(self, lat, lon, domain, c, cache_min_size=2048, cache_max_mb=2000, kids_max=300_000):
        lat = np.asarray(lat, dtype=np.float64)
        lon = np.asarray(lon, dtype=np.float64)
        (lo0, hi0), (lo1, hi1) = domain
        if lat.shape != lon.shape or lat.ndim != 1 or len(lat) < 1:
            raise ValueError("lat and lon must be 1-D arrays of the same length")
        if not (lo0 <= lat.min() and lat.max() < hi0 and lo1 <= lon.min() and lon.max() < hi1):
            raise ValueError("points must lie inside the domain")
        if len(np.unique(np.stack([lat, lon], axis=1), axis=0)) != len(lat):
            raise ValueError("points must be distinct (D is a set)")
        if not (c == 2 or (c >= 3 and (c - 1) & (c - 2) == 0)):
            raise ValueError("c must be 2 (2D-Tree) or 2^alpha + 1 (c-2D-DAG)")
        self.N, self.c = len(lat), c
        # distinct coordinate values per dimension, and every point's rank among them (0-based)
        self.values, self.ranks = [], []
        for col in (lat, lon):
            u, r = np.unique(col, return_inverse=True)
            self.values.append(u)
            self.ranks.append(r.astype(np.int32))
        self.root = (0, float(lo0), float(hi0), float(lo1), float(hi1))
        # cache of large nodes (|D_v| >= T); it changes only the speed, never the answers
        self.T = cache_min_size
        self._points = {}                        # key -> indices of D_v, while the memory budget lasts
        self._kids = {}                          # key -> children of the node, at most kids_max entries
        self._kids_max = kids_max                # (about 2.4 KB each; without a cap it grows with every query)
        self._cache_left = cache_max_mb * 1e6    # bytes left for _points

    # ------------------------------------------------------------------ structure
    def children(self, key, idx):
        """Children of the node `key` holding the points `idx`, in the order w_1, ..., w_c (with repeats when the
        augmented children coincide with w_1). Each child is (child_key, size, dim, rank_lo, rank_hi): it holds
        the points of idx whose rank along `dim` is in [rank_lo, rank_hi]."""
        if len(idx) >= self.T and key in self._kids:
            return self._kids[key]
        assert len(idx) >= 2, "children() is only defined for non-leaf nodes"
        level, a0, b0, a1, b1 = key
        dim = level % 2
        col = self.ranks[dim][idx]
        u, cnt = np.unique(col, return_counts=True)            # u_1 < ... < u_r (as ranks), and multiplicities
        if len(u) < 2:                                          # < 2 distinct coordinates: split the other way
            dim = 1 - dim
            col = self.ranks[dim][idx]
            u, cnt = np.unique(col, return_counts=True)
        r = len(u)
        h = (r + 1) // 2                                        # ceil(r/2)
        spans = [(1, h)]                                        # w_1
        if self.c > 2:
            delta = r // (2 * (self.c - 1))
            spans += [(j * delta + 1, j * delta + h) for j in range(1, self.c - 1)]
        spans.append((h + 1, r))                                # w_c
        cum = np.concatenate(([0], np.cumsum(cnt)))             # points with rank <= u_k:  cum[k]
        vals = self.values[dim][u]                              # the coordinates u_1 .. u_r
        p_lo, p_hi = (a0, b0) if dim == 0 else (a1, b1)
        out = []
        for g, hh in spans:                                     # child spans ranks g..hh (1-based)
            left = p_lo if g == 1 else float(vals[g - 1])
            right = p_hi if hh == r else float(vals[hh])        # = u_{hh+1}
            ck = (level + 1, left, right, a1, b1) if dim == 0 else (level + 1, a0, b0, left, right)
            out.append((ck, int(cum[hh] - cum[g - 1]), dim, int(u[g - 1]), int(u[hh - 1])))
        if len(idx) >= self.T and len(self._kids) < self._kids_max:
            self._kids[key] = out
        return out

    def points_of_child(self, child, idx):
        """Indices of the points of a child, from the indices `idx` of its parent."""
        ck, size, dim, rlo, rhi = child
        if size >= self.T and ck in self._points:
            return self._points[ck]
        col = self.ranks[dim][idx]
        sub = idx[(col >= rlo) & (col <= rhi)]
        if size >= self.T and sub.nbytes <= self._cache_left:
            self._points[ck] = sub
            self._cache_left -= sub.nbytes
        return sub

    def _check_query(self, x0, x1, s0, s1):
        """Q must be a non-empty rectangle inside the domain (so the root contains Q). Returns (qa0, qb0, qa1, qb1)."""
        q = (x0, x0 + s0, x1, x1 + s1)
        _, a0, b0, a1, b1 = self.root
        if not (s0 > 0 and s1 > 0 and a0 <= q[0] and q[1] <= b0 and a1 <= q[2] and q[3] <= b1):
            raise ValueError("query must be a non-empty rectangle inside the domain")
        return q

    @staticmethod
    def contains(key, qa0, qb0, qa1, qb1):
        """True iff Q = [qa0, qb0) x [qa1, qb1) is inside the rectangle of the node."""
        return key[1] <= qa0 and qb0 <= key[2] and key[3] <= qa1 and qb1 <= key[4]

    # ------------------------------------------------------------------ search
    def tree_src_search(self, x0, x1, s0, s1):
        """SRC-search on the 2D-Tree inside the index (children w_1 and w_c only): the nodes containing Q form one
        root-to-node path, and the answer is its last node. Used as a check. Returns (level, |D_v|)."""
        q = self._check_query(x0, x1, s0, s1)
        key, size, idx = self.root, self.N, np.arange(self.N, dtype=np.int32)
        while size > 1:
            kids = self.children(key, idx)
            for child in (kids[0], kids[-1]):
                if self.contains(child[0], *q):
                    idx = self.points_of_child(child, idx)
                    key, size = child[0], child[1]
                    break
            else:
                break
        return key[0], size

    def src_search(self, x0, x1, s0, s1, rng):
        """Randomized exhaustive SRC-search (Algorithm 1 of the paper) for Q = [x0, x0+s0) x [x1, x1+s1).
        rng must be a numpy Generator, np.random.default_rng(seed).
        Returns (level, level_deep, size, ncand, visited, tested), with the same meaning as in structures1d.py."""
        q = self._check_query(x0, x1, s0, s1)
        stack = [(self.root, self.N, np.arange(self.N, dtype=np.int32))]
        explored = {self.root}
        best, cands = self.N, [self.root]
        visited, tested = 0, 1
        while stack:
            key, size, idx = stack.pop()
            visited += 1
            if size < best:
                best, cands = size, [key]
            elif size == best and key != cands[0]:
                cands.append(key)                                # each node is visited once, so no duplicates
            if size <= 1:
                continue                                         # leaf
            for child in self.children(key, idx):
                ck = child[0]
                if ck not in explored:
                    explored.add(ck)
                    tested += 1
                    if self.contains(ck, *q):
                        stack.append((ck, child[1], self.points_of_child(child, idx)))
        key = cands[rng.integers(len(cands))]
        return key[0], max(k[0] for k in cands), best, len(cands), visited, tested
