"""Finite-state calculations for fixed floors. State = sorted (lead-1,device,remaining)."""
from functools import lru_cache
import math
from model import feasible, law, select, table
import numpy as np
import itertools as it
from time import perf_counter


def masks(rate):
    for bits in it.product((0, 1), repeat=len(rate)):
        yield tuple(i for i, b in enumerate(bits) if b), math.prod(x if b else 1 - x for x, b in zip(rate, bits))


def next_state(w, j, success):
    out = []
    for k, (h, i, r) in enumerate(w):
        if j == k:
            if success or r == 1:
                continue
            r -= 1
        out.append((h - 1, i, r))
    out = tuple(sorted(out))
    return out if feasible(out) else None


@lru_cache(None)
def edf_kernel(K, D, p, rate):
    """Closure from empty over both ACK branches, all arrival masks and phases."""
    m = len(K)
    states = [()]
    idx = {():0}
    edges = []
    credit = []
    for a, z in enumerate(states):
        for phase in range(m):
            for mask, prob in masks(rate):
                order = sorted(mask, key=lambda i:(i - phase)%m)
                w, accepted = select(list(z), order, K, D, 0)
                gain = sum(1 - (1 - p[i])**K[i] for i in accepted)
                credit.append((phase, a, prob*gain))
                outcomes = [(True, p[w[0][1]]), (False, 1 - p[w[0][1]])] if w else [(True, 1)]
                for ack, q in outcomes:
                    target = next_state(w, 0, ack)
                    assert target is not None
                    if target not in idx:
                        idx[target] = len(states)
                        states.append(target)
                    edges.append((phase, a, idx[target], prob*q))
    P = np.zeros((m, len(states), len(states)))
    R = np.zeros((m, len(states)))
    for h, a, b, x in edges:
        P[h, a, b] += x
    for h, a, x in credit:
        R[h, a] += x
    assert np.max(abs(P.sum(2) - 1)) < 1.e-12
    return P, R


@lru_cache(None)
def edf_values(K, D, p, rate, H):
    P, R = edf_kernel(K, D, p, rate)
    v = np.zeros((H + 1,) + R.shape)
    for h in range(1, H + 1):
        v[h] = R + np.einsum('ijk,ik->ij', P, np.roll(v[h - 1], -1, axis=0))
    return v


def bracket(K, D, p, rate, H, B):
    v = edf_values(K, D, p, rate, B)
    old = lo = hi = 0.
    for s in range(0, H, B):
        e = math.prod((1 - rate[i])**min(s, D[i] - 1) for i, k in enumerate(K) if k)
        b = v[min(B, H - s), s%len(K)]
        old += e*b[0]
        lo += e*b[0] + (1 - e)*min(b)
        hi += e*b[0] + (1 - e)*max(b)
    return np.array([old, lo, hi])


@lru_cache(None)
def actions(K, D, rate):
    # Every grouping is a (state, observed arrival mask) pair.
    states = [()]
    idx = {():0}
    start = []
    moves = []
    arrivals = list(masks(rate))
    for z in states:
        for mask, _ in arrivals:
            start.append(len(moves))
            options = [[0] + (list(range(K[i], D[i] + 1)) if K[i] else []) for i in mask]
            for b in it.product(*options):
                w = tuple(sorted(z + tuple((D[i] - 1, i, r) for i, r in zip(mask, b) if r)))
                if not feasible(w):
                    continue
                for j in [*range(len(w)), -1]:
                    zn = next_state(w, j, False)
                    if zn is None:
                        continue
                    za = next_state(w, j, True)
                    assert za is not None
                    for s in [za, zn]:
                        if s not in idx:
                            idx[s] = len(states)
                            states.append(s)
                    moves.append((w[j][1] if j >= 0 else len(D), idx[za], idx[zn]))
    start = np.array(start)
    assert np.all(np.diff(np.r_[start, len(moves)]) > 0)
    groups = np.repeat(np.arange(len(start)), np.diff(np.r_[start, len(moves)]))
    return states, np.array(moves).T, start, groups, np.array([v for _, v in arrivals])


def optimal(K, D, rate, probs, H, score=None):
    """Vectorized planning for a collection of rate vectors sharing the floor.
    Optionally evaluate the SAME first-maximizer policy at a different (true) p."""
    states, (i, a, b), start, group, mass = actions(K, D, rate)

    def init(probs):
        pr = np.column_stack((probs, np.zeros(len(probs))))
        v = np.zeros((len(pr), len(states)))
        for j, z in enumerate(states):
            for _, u, r in z:
                v[:, j] += 1 - (1 - pr[:, u])**r
        return pr[:, i], v
    x, v = init(probs)
    if score is not None:
        y, t = init(np.tile(score, (len(probs), 1)))
        ids = np.arange(len(i))[None, :]
        row = np.arange(len(probs))[:, None]

    def average(A):
        return A.reshape((len(probs), len(states), len(mass))) @ mass
    curve = [v[:, 0].copy()]
    for _ in range(H):
        q = x*(1 + v[:, a]) + (1 - x)*v[:, b]
        best = np.maximum.reduceat(q, start, axis=1)
        v = average(best)
        if score is not None:
            ind = np.minimum.reduceat(np.where(q == best[:, group], ids, len(i)), start, axis=1)
            u = y*(1 + t[:, a]) + (1 - y)*t[:, b]
            t = average(u[row, ind])
        curve.append(v[:, 0].copy())
    if score is not None:
        assert np.min(t[:, 0] - v[:, 0]) >= -1.e-8 or np.any(probs > score)
        return np.column_stack((v[:, 0], t[:, 0]))
    return np.array(curve).T


@lru_cache(None)
def oracle_curve(K, D, p, rate, H=512):
    return optimal(K, D, rate, np.array([p]), H)[0]


def mixture(n, p, eps, D, method, alpha=.025):
    laws = [law(n, alpha, method, x, e, d) for x, e, d in zip(p, eps, D)]
    for K in it.product(*[np.flatnonzero(v).tolist() for v in laws]):
        yield K, math.prod(v[k] for v, k in zip(laws, K))


def edf_mean(n, p, eps, D, rate, H, method, alpha=.025):
    return sum(w*edf_values(K, D, p, rate, H)[H, 0, 0] for K, w in mixture(n, p, eps, D, method, alpha))


def design_values(n, p, e, D, rate, T, method):
    H = T - 2*(n - 3)
    g = o = 0.
    for K, w in mixture(n, p, (e, e), D, method):
        g += w*edf_values(K, D, p, rate, T)[H, 0, 0]
        o += w*oracle_curve(K, D, p, rate, T)[H]
    return g, o


def robust(n, p, e, D, rate, T):
    H = T - 2*(n - 3)
    laws = []
    for x, d in zip(p, D):
        l, k, w = table(n, .025, 'CP', x, e, d)
        # Closed devices have no action. Keep their coverage probability separately.
        vals = [(0, 0., w[(k == 0)&(l <= x)].sum(), True), (0, 0., w[(k == 0)&(l > x)].sum(), False)]
        vals.extend((int(k[j]), l[j], w[j], l[j] <= x) for j in np.flatnonzero(k))
        laws.append([z for z in vals if z[2] > 0.])
    groups = {}
    for z in it.product(*laws):
        k, L, mass, cov = zip(*z)
        groups.setdefault(k, []).append((L, math.prod(mass), all(cov)))
    total = np.zeros(7)
    for K, row in groups.items():
        L, mass, good = zip(*row)
        v = optimal(K, D, rate, np.array(L), H, score=p)
        bound = oracle_curve(K, D, p, rate, T)[H]
        greedy = edf_values(K, D, p, rate, T)[H, 0, 0]
        assert max(v[:, 1]) <= bound + 1.e-8 and greedy <= bound + 1.e-8
        assert all(b >= a - 1.e-8 or not ok for (a, b), ok in zip(v, good))
        total += np.array([sum(mass), np.dot(mass, good), np.dot(mass, greedy*np.ones(len(mass))),
                np.dot(mass, v[:, 0]), np.dot(mass, v[:, 1]), np.dot(mass, np.array(good)*v[:, 0]), sum(mass)*bound])
    assert abs(total[0] - 1) < 1e-10
    return total
