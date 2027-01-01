"""Order-sensitive forward recursion of the historical two-device frozen-CS policy."""
from functools import lru_cache
from paths import BASE, OUT, ROOT
from model import feasible
from dynamic import masks, mixture, edf_mean
import sys, pandas as pd
sys.path.insert(0, str(BASE/'benchmark_code'))
from evidence_iot.packing import reserve
from collections import defaultdict


@lru_cache(None)
def forward_step(z, order, K, D):
    # Old simulator retains insertion order. Relative deadline uses current time = 0.
    def plan(w):
        return reserve([(a, d, r) for a, (d, i, r) in enumerate(w)], 0, 1, {a:i for a, (d, i, r) in enumerate(w)})
    for i in order:
        if not K[i]:
            continue
        tmp = z + ((D[i] - 1, i, K[i]),)
        if plan(tmp) is not None:
            z = tmp
    if not z:
        return None, (), ()
    schedule = plan(z)
    j = next(a for a, t in schedule.items() if 0 in t)

    def after(ack):
        v = tuple((d - 1, i, r - int(a == j)) for a, (d, i, r) in enumerate(z) if a != j or (not ack and r > 1))
        assert feasible(v)
        return v
    return z[j][1], after(True), after(False)


def expectation(K, p, rate, D, H):
    states = {():1.}
    y = 0.
    for t in range(H + max(D) - 1):
        nxt = defaultdict(float)
        for z, weight in states.items():
            for mask, prob in (masks(rate) if t < H else [((), 1.)]):
                order = tuple(sorted(mask, key=lambda i:(i - t)%2))
                i, plus, minus = forward_step(z, order, K, D)
                if i is None:
                    nxt[()] += weight*prob
                else:
                    y += weight*prob*p[i]
                    nxt[plus] += weight*prob*p[i]
                    nxt[minus] += weight*prob*(1 - p[i])
        states = nxt
    assert set(states) == {()} and abs(states[()] - 1) < 1.e-10
    return y


if __name__ == '__main__':
    results = []
    old = pd.read_csv(BASE/'original/block_bound_summary.csv.gz')
    for row in old.itertuples():
        het = row.scenario == 'heterogeneous'
        p = (.92, .78) if het else (.90, .83)
        rate = (.35,)*2 if het else (float(row.scenario.split('_')[1]),)*2
        D = (2, 3) if het else (3, 3)
        E = (.55, .35) if het else (.3, .3)
        y = sum(w*expectation(K, p, rate, D, 120) for K, w in mixture(8, p, E, D, 'CS'))
        edf = edf_mean(8, p, E, D, rate, 120, 'CS')
        results.append((row.scenario, row.monte_carlo_mean, row.exact_full_policy_expectation, y, edf))
    d = pd.DataFrame(results, columns='scenario MC archivedDP insertionFlow EDF'.split())
    d.to_csv(OUT/'old_flow.csv', index=False)
    print(d.to_string(index=False))
