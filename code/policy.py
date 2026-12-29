"""Deploy the precomputed controller on independent arrivals, training and ACKs."""
from functools import lru_cache
from model import OUT, feasible, table
import numpy as np
from dynamic import optimal, actions, oracle_curve
from itertools import product
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
REPS = 10000
REF = (.90, .83)
D = (3, 3)
RATE = (.35, .35)


@lru_cache(None)
def build(K, H):
    """Back up the controller for design profile REF. Return executable decisions."""
    states, index, start, group, mass = actions(K, D, RATE)
    ids = {z:j for j, z in enumerate(states)}
    i, a, b = index
    x = np.array([*REF, 0.])[i]
    v = np.array([sum(1 - (1 - REF[u])**r for _, u, r in z) for z in states])
    # Rebuild the list of decisions from the action definition.
    acts = []
    for z in states:
        for bits in product((0, 1), repeat=2):
            opts = [[0] + (list(range(K[u], 4)) if present and K[u] else []) for u, present in enumerate(bits)]
            for c in product(*opts):
                w = tuple(sorted(z + tuple((2, u, r) for u, r in enumerate(c) if r)))
                if not feasible(w):
                    continue
                for j in [*range(len(w)), -1]:
                    # Direct execution of NACK, checking the next slot.
                    y = list(w)
                    if j >= 0:
                        h, u, r = y.pop(j)
                        if r > 1:
                            y.append((h, u, r - 1))
                    if feasible(y, 1):
                        assert ids[tuple(sorted((h - 1, u, r) for h, u, r in y))] == b[len(acts)]
                        acts.append((c, w, j))
    assert len(acts) == len(i)

    def backup(v):
        q = x*(1 + v[a]) + (1 - x)*v[b]
        best = np.maximum.reduceat(q, start)
        chosen = np.minimum.reduceat(np.where(q == best[group], np.arange(len(q)), len(q)), start)
        return best.reshape((len(states), 4)) @ mass, chosen.reshape((len(states), 4))
    decisions = [None]
    for _ in range(H):
        v, c = backup(v)
        decisions.append(c)
    assert abs(v[0] - oracle_curve(K, D, REF, RATE, 512)[H]) < 1e-9
    return ids, acts, decisions


def run(case):
    title, e, n1, n2, p, start = case
    H = 518 - n1 - n2
    tab = [table(n, .025, 'CP', x, e, 3)[1] for n, x in zip((n1, n2), p)]
    rows = []
    for seed in range(start, start + REPS):
        rng = np.random.default_rng(seed)
        X = rng.random((514, 2))
        # Common prefixes across designs. The absolute slot indexes share a traffic tape.
        S = [int(sum(X[:n, u] < p[u])) for u, n in enumerate([n1, n2])]
        K = tuple(int(v[s]) for v, s in zip(tab, S))
        obs = rng.random((512, 2)) < .35
        U = rng.random((514, 2))
        mask = (obs[:, 0]*2 + obs[:, 1]).tolist()
        ids, acts, dec = build(K, H)
        A = [0, 0]
        Y = [0, 0]
        bad = failed = 0
        z = ()
        for t in range(512 - H, 514):
            if t < 512:
                c, w, j = acts[dec[512 - t][ids[z], mask[t]]]
                for u, r in enumerate(c):
                    if r:
                        assert obs[t, u] and 0 < K[u] <= r <= 3
                        A[u] += 1
                        bad += int((1 - p[u])**r > e + 1.e-13)
            else:
                w, j = z, (0 if z else -1)
            y = list(w)
            if j >= 0:
                h, u, r = y.pop(j)
                if U[t, u] < p[u]:
                    Y[u] += 1
                elif r > 1:
                    y.append((h, u, r - 1))
                else:
                    failed += 1
            assert feasible(y, 1)
            z = tuple(sorted((h - 1, u, r) for h, u, r in y))
        assert not z and sum(A) == sum(Y) + failed
        rows.append((title, e, *p, seed, n1, n2, H, *S, *K, *obs.sum(axis=0), *A, *Y, failed, bad, sum(Y)))
    return rows


if __name__ == '__main__':
    cases = [(name, e, n1, n2, p, 9600000 + 10000*i)
            for i, p in enumerate([REF, (.93, .87), (.88, .80)])
            for name, e, n1, n2 in [('balanced', .05, 42, 42), ('free05', .05, 32, 52), ('free01', .01, 110, 16), ('access01', .01, 57, 303), ('equal01', .01, 81, 81), ('access05', .05, 52, 52)]]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = [row for x in ex.map(run, cases) for row in x]
    df = pd.DataFrame(rows, columns='design eps p1 p2 seed n1 n2 H s1 s2 k1 k2 G1 G2 A1 A2 Y1 Y2 failures unsafe delivered'.split())
    df.to_csv(OUT/'control_runs.csv.gz', index=False)
    summary = []
    comparisons = []
    for p, d in df.groupby(['p1', 'p2']):
        W = np.random.default_rng(int(d.seed.min()) + 30).multinomial(REPS, [1/REPS]*REPS, size=2000).astype(float)
        values = {}
        for title, x in d.groupby('design'):
            x = x.sort_values('seed')
            v = x.delivered.to_numpy()
            assert len(v) == REPS
            values[title] = v
            summary.append([*p, title, v.mean(), *np.quantile(W @ v/REPS, [.025, .975]), x.Y1.sum()/x.G1.sum(), x.Y2.sum()/x.G2.sum(), (x.k1 > 0).mean(), (x.k2 > 0).mean(), (x.unsafe > 0).sum()])
        for u, v in [('free05', 'balanced'), ('free05', 'access05'), ('free01', 'equal01'), ('access01', 'free01')]:
            a = values[u] - values[v]
            comparisons.append([*p, u, v, a.mean(), *np.quantile(W @ a/REPS, [.025, .975])])
    s = pd.DataFrame(summary, columns='p1 p2 design mean lo hi service1 service2 open1 open2 unsafeRuns'.split())
    s.to_csv(OUT/'control_summary.csv', index=False)
    pd.DataFrame(comparisons, columns='p1 p2 first second mean lo hi'.split()).to_csv(OUT/'control_pairs.csv', index=False)
    print(s.round(4).to_string(index=False))
