"""Maximin training design with a minimum opening probability on each device.
The reference profile drives planning. It is never link evidence."""
from dynamic import edf_values, optimal, oracle_curve
import itertools as it
from model import OUT, law
import numpy as np
import pandas as pd


def opt_design(ref, e, rate, T=512):
    D = (3, 3)
    first = 3
    end = T + 2
    n1, n2 = np.triu_indices(end - first + 1)
    a, b = n1 + first, end - n2
    H = T + 2*first - a - b
    assert H.min() == 1
    W = [np.array([law(n, .025, 'CP', x, e, 3) for n in range(3, end + 1)]) for x in ref]
    u, v = W[0][a - first], W[1][b - first]
    full = np.zeros(len(H))
    simple = np.zeros_like(full)
    for K in it.product(range(4), repeat=2):
        w = u[:, K[0]]*v[:, K[1]]
        full += w*oracle_curve(K, D, ref, rate, T)[H]
        simple += w*edf_values(K, D, ref, rate, T)[H, 0, 0]
    return pd.DataFrame(dict(n1=a, n2=b, H=H, u1=1 - u[:, 0], u2=1 - v[:, 0], optimal=full, edf=simple))


def deploy(ref, p, e, rate, n1, n2, T=512):
    D = (3, 3)
    H = T + 6 - n1 - n2
    L = [law(n, .025, 'CP', x, e, 3) for n, x in zip((n1, n2), p)]
    score = np.zeros(3)
    for K in it.product(range(4), repeat=2):
        w = L[0][K[0]]*L[1][K[1]]
        if w > 0:
            _, q = optimal(K, D, rate, np.array([ref]), H, score=p)[0]
            b = oracle_curve(K, D, p, rate, T)[H]
            assert q <= b + 1.e-8
            score += w*np.array([q, b, edf_values(K, D, p, rate, T)[H, 0, 0]])
    return [1 - L[0][0], 1 - L[1][0], *score]


def access_limits(ref):
    rows = []
    for e in [.05, .01]:
        probs = np.array([[1 - law(n, .025, 'CP', x, e, 3)[0] for n in range(3, 1001)] for x in ref])
        for rho in (.5, .68, .69, .8, .9, .95):
            mins = [min(np.flatnonzero(w >= rho), default=9999) + 3 for w in probs]
            rows.append([e, rho, *mins, sum(mins) - 6 + 1])
    pd.DataFrame(rows, columns="eps rho n1 n2 minimumT".split()).to_csv(OUT/"access.csv", index=False)


if __name__ == '__main__':
    results = []
    tests = []
    ref = (.90, .83)
    access_limits(ref)
    for rate in ((.35, .35), (.7, .7), (.55, .15)):
        for e in (.05, .01):
            grid = opt_design(ref, e, rate)
            for rho in np.arange(101)/100:
                ok = grid[(grid.u1 >= rho)&(grid.u2 >= rho)]
                for balance, subset in [('free', ok), ('equal', ok[ok.n1 == ok.n2])]:
                    if len(subset) == 0:
                        continue
                    best = subset.loc[subset.optimal.idxmax()]
                    results.append([*rate, e, balance, rho, *best])
                    if balance == 'free' and rho in (0., .5, .8, .9) and rate == (.35, .35):
                        n1, n2 = int(best.n1), int(best.n2)
                        for p in [ref, (.93, .87), (.95, .95), (.88, .80)]:
                            x = deploy(ref, p, e, rate, n1, n2)
                            if p == ref:
                                assert abs(x[2] - best.optimal) < 1.e-7
                            if min(np.subtract(p, ref)) >= 0:
                                assert x[2] >= best.optimal - 1.e-7
                            tests.append([e, rho, n1, n2, *p, *x])
    df = pd.DataFrame(results, columns='lambda1 lambda2 eps rule rho n1 n2 H a1 a2 optimal edf'.split())
    df.to_csv(OUT/'design_frontier.csv', index=False)
    pd.DataFrame(tests, columns='eps rho n1 n2 p1 p2 a1 a2 deployed informed edf'.split()).to_csv(OUT/'planned.csv', index=False)
    print(df.query('lambda1==.35 and rho in [0,.5,.8,.9]').round(4).to_string(index=False))
