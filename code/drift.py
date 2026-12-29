"""Paired deterministic change of channel. Same observations and tape as the drop design."""
import pandas as pd
from experiment import designs, rollout
from model import OUT, floor_at, lower
import numpy as np


def run():
    g = next(x for x in designs() if x.name == 'drop')
    H = g.T - g.F
    L = lower(g.n, g.alpha, 'CP')
    estimates = []
    for gamma in [0., .05, .10, .15, .20]:
        K = [floor_at(max(0., l - gamma), g.eps, g.d) for l in L]
        estimates.append((gamma, K))
    data = []
    for seed in range(g.start, g.start + g.reps):
        rng = np.random.default_rng(seed)
        S = (rng.random((g.n, 2)) < np.array(g.p)).sum(axis=0)
        train = int(rng.binomial(g.F*2, g.rate))
        arr = [[] for _ in range(H)]
        for t, i in zip(*[x.tolist() for x in np.nonzero(rng.random((H, 2)) < g.rate)]):
            arr[t].append(i)
        for t, a in enumerate(arr):
            if len(a) > 1:
                a.sort(key=lambda i:(i - t)%2)
        U = rng.random((H + g.d - 1, 2))
        for gamma, keys in estimates:
            k = [keys[s] for s in S]
            v, adm, fail = rollout(g, k, arr, U, train, 'CP', seed)
            v.update(gamma=gamma, k1=k[0], k2=k[1], a1=adm[0], a2=adm[1])
            data.append(v)
    a = pd.DataFrame(data)
    b = pd.read_csv(OUT/'runs/drop.csv.gz')
    assert np.array_equal(a[a.gamma == 0].delivered.values, b[b.method == 'CP'].delivered.values)
    a.to_csv(OUT/'drift_runs.csv.gz', index=False)
    rows = []
    W = np.random.default_rng(g.start + 2900000).multinomial(1000, np.full(1000, .001), size=2000).astype(float)
    for gamma, x in a.groupby('gamma'):
        row = dict(gamma=gamma, closed1=(x.k1 == 0).sum(), closed2=(x.k2 == 0).sum(), straddle=x.straddle.sum(), postUnsafeRuns=(x.postBad > 0).sum())
        for k, i, j in [('full', 'delivered', 'offered'), ('pre', 'preF', 'preA'), ('post', 'postF', 'postA'), ('unsafe', 'postBad', 'postA')]:
            r = x[i].sum()/x[j].sum()
            num, den = W @ x[i].to_numpy(), W @ x[j].to_numpy()
            lo, hi = np.quantile(num[den > 0]/den[den > 0], [.025, .975])
            row.update({k:r, k + 'Lo':lo, k + 'Hi':hi})
        rows.append(row)
    res = pd.DataFrame(rows)
    print(res.round(5).to_string(index=False))
    res.to_csv(OUT/'drift.csv', index=False)


if __name__ == '__main__':
    run()
