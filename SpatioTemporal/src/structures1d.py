import numpy as np


class CDag1D:
    def __init__(self, times, M, c):
        raw = np.asarray(times)
        if raw.ndim != 1 or len(raw) < 1:
            raise ValueError("times must be a non-empty 1-D array")
        if not np.all(np.equal(np.mod(raw, 1), 0)):
            raise ValueError("times must be integers (D is a subset of [M])")
        t = raw.astype(np.int64)
        if np.any(t[1:] <= t[:-1]):
            raise ValueError("times must be sorted and distinct")
        if t[0] < 0 or t[-1] >= M:
            raise ValueError("times must lie in [0, M)")
        if not (c == 2 or (c >= 3 and (c - 1) & (c - 2) == 0)):
            raise ValueError("c must be 2 (Tree) or 2^alpha + 1 (c-DAG)")
        self.N, self.M, self.c = len(t), int(M), c
        # cut points y_0 = 0, y_i = t_i (0 < i < N), y_N = M; a python list is fastest for scalar access
        y = t.tolist()
        y[0] = 0
        self.y = y + [int(M)]
        self.root = (0, 0, self.N)

    # ------------------------------------------------------------------ structure
    def range(self, node):
        """Canonical range [y_lo, y_hi) of a node."""
        return self.y[node[1]], self.y[node[2]]

    def children(self, node):
        """The distinct children of a node, in the order w_1, ..., w_c ([] for a leaf)."""
        level, lo, hi = node
        r = hi - lo
        if r <= 1:
            return []
        h = (r + 1) // 2                                    # ceil(r/2)
        starts = [0]                                        # w_1
        if self.c > 2:
            delta = r // (2 * (self.c - 1))
            starts += [j * delta for j in range(1, self.c - 1)]   # w_2 .. w_{c-1} (all = w_1 if delta = 0)
        out = []
        for g in starts:
            ch = (level + 1, lo + g, lo + g + h)
            if ch not in out:
                out.append(ch)
        out.append((level + 1, lo + h, hi))                 # w_c
        return out

    def _check_query(self, x, s):
        """Q = [x, x+s) must be non-empty and inside [0, M) (so the root contains Q). Returns (qa, qb)."""
        qa, qb = x, x + s
        if not (s > 0 and 0 <= qa and qb <= self.M):
            raise ValueError(f"query [{qa}, {qb}) must be non-empty and inside [0, {self.M})")
        return qa, qb

    def contains(self, node, qa, qb):
        """True iff Q = [qa, qb) is inside range_v."""
        return self.y[node[1]] <= qa and qb <= self.y[node[2]]

    # ------------------------------------------------------------------ search
    def tree_src(self, x, s):
        """SRC on the Tree part (children w_1 and w_c only): the nodes containing Q form one root path, and the
        answer is its last node. Used as a check. Returns (level, size)."""
        qa, qb = self._check_query(x, s)
        node = self.root
        while node[2] - node[1] > 1:
            level, lo, hi = node
            h = (hi - lo + 1) // 2
            left, right = (level + 1, lo, lo + h), (level + 1, lo + h, hi)
            if self.contains(left, qa, qb):
                node = left
            elif self.contains(right, qa, qb):
                node = right
            else:
                break
        return node[0], node[2] - node[1]

    def rand_exh_src(self, x, s, rng):
        """Randomized exhaustive SRC-search (PODS Algorithm 4) for Q = [x, x+s).
        rng must be a numpy Generator, np.random.default_rng(seed).
        Returns (level, level_deep, size, ncand, visited, tested):
          level, size = level and |D_v| of the returned node,
          level_deep  = level of a deepest candidate (= level when N is a power of two, as in our experiments),
          ncand       = number of candidates (valid nodes of minimum |D_v|),  entropy = log2(ncand),
          visited     = number of nodes containing Q (search cost),
          tested      = number of containment tests (one per distinct node reached, including the root;
                        the root contains Q because Q is checked to lie inside [0, M))."""
        qa, qb = self._check_query(x, s)
        stack, explored = [self.root], {self.root}
        best, cands = self.N, [self.root]
        visited, tested = 0, 1
        while stack:
            v = stack.pop()
            visited += 1
            size = v[2] - v[1]
            if size < best:
                best, cands = size, [v]
            elif size == best and v != cands[0]:
                cands.append(v)                              # each node is visited once, so no duplicates
            for w in self.children(v):
                if w not in explored:
                    explored.add(w)
                    tested += 1
                    if self.contains(w, qa, qb):
                        stack.append(w)
        v = cands[rng.integers(len(cands))]
        return v[0], max(w[0] for w in cands), best, len(cands), visited, tested