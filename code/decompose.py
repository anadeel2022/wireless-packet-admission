"""Separate fluctuation in the distribution of training records from service noise."""
from dynamic import optimal
import itertools as it
from model import OUT, law
import numpy as np
import pandas as pd

ref = (.90, .83)
rates = (.35, .35)
D = (3, 3)


def controller_check():
    results = []
    conditionals = []
    data = pd.read_csv(OUT/'control_runs.csv.gz')
    for (p1, p2, me), d in data.groupby(['p1', 'p2', 'design']):
        p = (p1, p2)
        e = d.eps.iloc[0]
        n = (int(d.n1.iloc[0]), int(d.n2.iloc[0]))
        H = int(d.H.iloc[0])
        probs = [law(k, .025, 'CP', x, e, 3) for k, x in zip(n, p)]
        theory = 0.
        fitted = np.zeros(len(d))
        ks = d[['k1', 'k2']].to_numpy()
        for K in it.product(range(4), repeat=2):
            w = probs[0][K[0]]*probs[1][K[1]]
            if w == 0:
                continue
            _, u = optimal(K, D, rates, np.array([ref]), H, score=p)[0]
            theory += w*u
            ix = (ks == K).all(1)
            fitted[ix] = u
            conditionals.append([p1, p2, me, *K, w, ix.mean(), u, d.delivered.to_numpy()[ix].mean() if ix.any() else None])
        y = d.delivered.to_numpy()
        resid = y - fitted
        se = resid.std(ddof=1)/np.sqrt(len(y))
        results.append([p1, p2, me, theory, y.mean(), fitted.mean(), fitted.mean() - theory, resid.mean(), se, resid.mean()/se])
    a = pd.DataFrame(results, columns='p1 p2 design population simulated empiricalMixture trainingDifference residual se residualZ'.split())
    a.to_csv(OUT/'control_decomposition.csv', index=False)
    pd.DataFrame(conditionals, columns='p1 p2 design k1 k2 prob observed exact delivered'.split()).to_csv(OUT/'conditional_service.csv', index=False)
    print(a[a.p1 == .90].round(5).to_string(index=False))


def edf_check():
    from experiment import designs
    df = pd.read_csv(OUT/'exact_greedy.csv')
    z = []
    for g in designs():
        if g.name not in set(df.scenario):
            continue
        d = pd.read_csv(OUT/'runs'/(g.name + '.csv.gz'))
        for me, x in d.groupby('method'):
            exact = df.query('scenario==@g.name and method==@me')['mean'].iloc[0]
            y = x.delivered.to_numpy()
            se = y.std(ddof=1)/np.sqrt(len(y))
            z.append((g.name, me, exact, y.mean(), se, (y.mean() - exact)/se))
    pd.DataFrame(z, columns="scenario method expected simulated se z".split()).to_csv(OUT/'edf_check.csv', index=False)


if __name__ == '__main__':
    controller_check()
    edf_check()
