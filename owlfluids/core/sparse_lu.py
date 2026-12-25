"""Sparse LU of the Newton matrix ``I - h J`` on a fixed elimination order.

The Jacobian's pattern is fixed when the network is built and structurally
symmetric (every link couples the states at both its ends both ways), so the
whole elimination is planned once: a minimum-degree order keeps the fill small
(a fluid network is close to a tree), the filled pattern is laid out in one flat
array, and every multiply-subtract of the factorization is listed as three indices
into it. Factoring is then a single pass over that list, and a solve one pass over
each triangle, with no searching and no pivoting.

Without pivoting a factorization can meet a pivot too small to trust. ``factor``
reports it (as it does a non-finite entry), and the caller then factors with
partial pivoting on the banded matrix instead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

jit = nb.njit(cache=True, nogil=True, _nrt=False, error_model="numpy")

# a pivot smaller than this share of what was added up into it (cancellation) is not
# trusted: the caller refactors with pivoting
PIVOT_TOL = 1e-8


@dataclass
class SparsePlan:
    perm: np.ndarray  # elimination position -> state
    iperm: np.ndarray  # state -> elimination position
    a_map: np.ndarray  # each Jacobian entry (CSC order) -> its slot in the factors
    diag: np.ndarray  # slot of each diagonal entry, by position
    l_ptr: np.ndarray  # per position k: its column of L, below the diagonal
    l_idx: np.ndarray  # ... slots
    l_row: np.ndarray  # ... rows
    u_ptr: np.ndarray  # per position k: its row of U, right of the diagonal
    u_idx: np.ndarray
    u_col: np.ndarray
    op_ptr: np.ndarray  # per position k: slots updated by L[:, k] x U[k, :], row-major
    op_idx: np.ndarray
    nnz: int

    def arrays(self) -> tuple:
        return (self.iperm, self.a_map, self.diag, self.l_ptr, self.l_idx, self.l_row, self.u_ptr, self.u_idx,
                self.u_col, self.op_ptr, self.op_idx)


def _min_degree(adj: list[set]) -> list[int]:
    """Minimum-degree order of a symmetric graph, eliminating with exact fill (ties: lowest index)."""
    n = len(adj)
    g = [set(a) for a in adj]
    done = [False] * n
    order = []
    for _ in range(n):
        best, deg = -1, n + 1
        for v in range(n):
            if not done[v] and len(g[v]) < deg:
                best, deg = v, len(g[v])
        nb_ = g[best]
        for a in nb_:
            g[a].discard(best)
            g[a] |= nb_ - {a}
        done[best] = True
        order.append(best)
        g[best] = set()
    return order


def plan(n: int, col_ptr: np.ndarray, col_rows: np.ndarray) -> SparsePlan:
    """Plan the elimination for the CSC pattern (``col_ptr``, ``col_rows``) of an n x n Jacobian."""
    adj = [set() for _ in range(n)]
    for j in range(n):
        for idx in range(col_ptr[j], col_ptr[j + 1]):
            i = int(col_rows[idx])
            if i != j:
                adj[i].add(j)
                adj[j].add(i)
    perm = np.array(_min_degree(adj), dtype=np.int64)
    iperm = np.empty(n, dtype=np.int64)
    iperm[perm] = np.arange(n)

    # symbolic elimination in that order: the higher neighbours of each position, with fill
    upper = [set() for _ in range(n)]
    for i in range(n):
        for j in adj[i]:
            a, b = iperm[i], iperm[j]
            if a < b:
                upper[a].add(b)
    for k in range(n):
        nk = sorted(upper[k])
        if nk:
            parent = nk[0]  # the elimination tree: k's fill all lands on its parent
            upper[parent] |= set(nk[1:])
    slot = {}
    for k in range(n):
        slot[(k, k)] = len(slot)
        for j in sorted(upper[k]):
            slot[(k, j)] = len(slot)
            slot[(j, k)] = len(slot)

    a_map = np.empty(len(col_rows), dtype=np.int64)
    for j in range(n):
        for idx in range(col_ptr[j], col_ptr[j + 1]):
            a_map[idx] = slot[(iperm[col_rows[idx]], iperm[j])]
    diag = np.array([slot[(k, k)] for k in range(n)], dtype=np.int64)
    l_ptr, l_idx, l_row, u_ptr, u_idx, u_col, op_ptr, op_idx = [0], [], [], [0], [], [], [0], []
    for k in range(n):
        nk = sorted(upper[k])
        for i in nk:
            l_idx.append(slot[(i, k)])
            l_row.append(i)
            u_idx.append(slot[(k, i)])
            u_col.append(i)
        for i in nk:
            for j in nk:
                op_idx.append(slot[(i, j)])
        l_ptr.append(len(l_idx))
        u_ptr.append(len(u_idx))
        op_ptr.append(len(op_idx))

    def arr(v):
        return np.array(v, dtype=np.int64)

    return SparsePlan(perm, iperm, a_map, diag, arr(l_ptr), arr(l_idx), arr(l_row), arr(u_ptr), arr(u_idx),
                      arr(u_col), arr(op_ptr), arr(op_idx), len(slot))


@jit
def factor(h, jvals, sp, lu, scale):
    """LU-factor ``I - h J`` into ``lu`` (``J``'s values in ``jvals``, CSC order of the plan).

    ``scale`` is scratch (one per state). Returns False if a pivot cancelled away or
    anything is not finite: the caller then factors with pivoting instead.
    """
    iperm, a_map, diag, l_ptr, l_idx, l_row, u_ptr, u_idx, u_col, op_ptr, op_idx = sp
    n = diag.shape[0]
    lu[:] = 0.0
    for k in range(n):
        lu[diag[k]] = 1.0
    for idx in range(a_map.shape[0]):
        lu[a_map[idx]] -= h * jvals[idx]
    # what lands on each diagonal entry: its own value, then every product subtracted from
    # it. A pivot much smaller than that cancelled away and is not to be trusted (a test in
    # the entry's own units, so the mix of kg, J and K across a row does not matter)
    big = 0.0
    for k in range(n):
        s = abs(lu[diag[k]])
        scale[k] = s
        for q in range(l_ptr[k], l_ptr[k + 1]):
            s = max(s, abs(lu[l_idx[q]]), abs(lu[u_idx[q]]))
        if s > big:
            big = s
    if not (big < 1e300):  # also catches nan
        return False
    for k in range(n):
        d = lu[diag[k]]
        if not abs(d) > PIVOT_TOL * scale[k]:
            return False
        q0 = l_ptr[k]
        m = l_ptr[k + 1] - q0
        for a in range(m):
            lu[l_idx[q0 + a]] /= d
        o = op_ptr[k]
        for a in range(m):
            lik = lu[l_idx[q0 + a]]
            if lik == 0.0:
                o += m
                continue
            for b in range(m):
                p = lik * lu[u_idx[q0 + b]]
                lu[op_idx[o]] -= p
                if a == b:
                    scale[l_row[q0 + a]] += abs(p)
                o += 1
    return True


@jit
def solve(sp, lu, b, y):
    """Solve with the factors from ``factor``: ``b`` (by state) is overwritten with the solution.
    ``y`` is scratch, one per state."""
    iperm, a_map, diag, l_ptr, l_idx, l_row, u_ptr, u_idx, u_col, op_ptr, op_idx = sp
    n = diag.shape[0]
    for i in range(n):
        y[iperm[i]] = b[i]
    for k in range(n):
        yk = y[k]
        if yk != 0.0:
            for q in range(l_ptr[k], l_ptr[k + 1]):
                y[l_row[q]] -= lu[l_idx[q]] * yk
    for k in range(n - 1, -1, -1):
        s = y[k]
        for q in range(u_ptr[k], u_ptr[k + 1]):
            s -= lu[u_idx[q]] * y[u_col[q]]
        y[k] = s / lu[diag[k]]
    for i in range(n):
        b[i] = y[iperm[i]]
