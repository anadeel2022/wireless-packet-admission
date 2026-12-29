"""Statistical gates and one-slot, one-radio resource accounting."""
from pathlib import Path
from functools import lru_cache
import math
import numpy as np
from scipy.special import betaincinv, betaln, xlogy
from scipy.stats import binom
BASE = Path(__file__).resolve().parents[1]
OUT = BASE/'data'
OUT.mkdir(exist_ok=True)
METHODS = ('CS', 'CP', 'MLE', 'True')


def floor_at(q, eps, d):
    # Zero in files is a closed gate. Use exact decimal cross-check for close ties.
    for k in range(1, d + 1):
        x = (1 - q)**k
        if abs(x - eps) < 1.e-14:
            from decimal import Decimal
            if (1 - Decimal(str(q)))**k <= Decimal(str(eps)):
                return k
        elif x < eps:
            return k
    return 0


@lru_cache(None)
def lower(n, alpha, method):
    s = np.arange(n + 1)
    if method == 'MLE':
        return s/n
    if method == 'CP':
        return np.r_[0., betaincinv(s[1:], n - s[1:] + 1, alpha)]
    assert method == 'CS'
    c = betaln(s + .5, n - s + .5) - betaln(.5, .5) + np.log(alpha)
    lo = np.zeros(n + 1)
    hi = s/n
    for _ in range(58):
        x = (hi + lo)*.5
        b = c >= xlogy(s, x) + xlogy(n - s, 1 - x)
        lo = np.where(b, x, lo)
        hi = np.where(b, hi, x)
    return lo


@lru_cache(None)
def table(n, alpha, method, p, eps, d):
    s = np.arange(n + 1)
    L = np.full(n + 1, p) if method == 'True' else lower(n, alpha, method)
    K = np.zeros(n + 1, dtype=int)
    for k in range(d, 0, -1):
        theta = 1 - eps**(1/k)
        if method == 'CP':
            tail = binom.sf(s - 1, n, theta)
            assert np.min(np.abs(tail - alpha)) > 1e-12, 'CP boundary requires high precision'
            ok = tail < alpha
            assert np.all(ok == (L >= theta))
        elif method == 'MLE':
            # Exact rational plug-in threshold on the specified decimal epsilon.
            from fractions import Fraction
            v = Fraction(str(eps))
            ok = np.array([(n - int(t))**k*v.denominator <= n**k*v.numerator for t in s])
        elif method == 'True':
            v = floor_at(p, eps, d)
            ok = np.full(n + 1, v > 0 and v <= k)
        else:
            assert np.min(np.abs(L - theta)) > 1.e-13
            ok = L > theta
        K[ok] = k
    assert np.all(np.diff(np.where(K == 0, d + 1, K)) <= 0)
    return L, K, binom.pmf(s, n, p)


def law(n, alpha, method, p, eps, d):
    L, K, w = table(n, alpha, method, p, eps, d)
    return np.bincount(K, weights=w, minlength=d + 1)

# Slot representation uses (absolute last slot, device, remaining attempts).
def select(z, arrivals, K, D, t):
    """Return EDF-ordered commitments after the batch, and the accepted devices.
    z has no unarrived jobs. arrivals must already be in rotating priority."""
    if not arrivals:
        return z, []
    end = max(D)
    work = [0]*(end + 1)
    for due, i, r in z:
        work[due - t + 1] += r
    for h in range(1, end + 1):
         work[h] += work[h - 1]
    w = list(z)
    admitted = []
    for i in arrivals:
        k = K[i]
        if not k:
            continue
        h0 = D[i]
        if any(work[h] + k > h for h in range(h0, end + 1)):
            continue
        for h in range(h0, end + 1):
            work[h] += k
        admitted.append(i)
        w.append((t + h0 - 1, i, k))
    w.sort()
    return w, admitted


def execute(w, ack):
    due, i, r = w[0]
    if ack or r == 1:
        w.pop(0)
    else:
        w[0] = (due, i, r - 1)
    return w


def feasible(z, t=0):
    total = 0
    for due, i, r in sorted(z):
        total += r
        if total > due - t + 1 or r < 1:
            return False
    return True
