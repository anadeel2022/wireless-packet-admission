"""Recheck fixed-binomial cutoff counts independently using decimal tail recurrence."""
from decimal import Decimal as Dec, localcontext
import json
import pandas as pd
import math
from model import OUT, table
import numpy as np
from experiment import designs


def threshold(epsilon, k):
    # 1 - epsilon**(1/k) in decimal arithmetic
    return 1 - (epsilon.ln()/k).exp()


def tail(n, s, x):
    if s > n:
        return Dec(0)
    if s == 0:
        return Dec(1)
    term = Dec(math.comb(n, s))*x**s*(1 - x)**(n - s)
    z = term
    for j in range(s, n):
        term = term*(n - j)*x/((j + 1)*(1 - x))
        z += term
    return z


def checks():
    cases = set()
    for g in designs():
        cases.add((g.n, g.denom or g.m, str(g.eps), g.d))
    for n in range(3, 1001):
        cases.add((n, 2, '0.01', 3))
        cases.add((n, 2, '0.05', 3))
    for n in range(1, 261):
        for eps in ['0.3', '0.1', '0.05', '0.01', '0.001']:
            cases.add((n, 2, eps, 3))
    for n in range(3, 201):
        for size in (2,4,8,16):
            cases.add((n,size,"0.05",3))
    for n in (21,29,37,44,55,65,82,105):
        cases.add((n,8,"0.05",7))
    for n in range(3,106):
        cases.add((n, 8, '0.05', 3))
    for e, d in [('0.55', 2), ('0.35', 3)]:
        cases.add((8, 2, e, d))
    for n in (8, 64):
        for e in np.geomspace(.001, .50, 201):
            cases.add((n, 2, str(e), 3))
    rows = []
    with localcontext() as ctx:
        ctx.prec = 65
        for n, m, e, d in sorted(cases):
            alpha = Dec('.05')/m
            _, k, w = table(n, .05/m, 'CP', .9, float(e), d)
            for h in range(1, d + 1):
                j = int(min(np.flatnonzero((k <= h)&(k > 0)), default=n + 1))
                x = threshold(Dec(e), h)
                above = tail(n, j, x)
                below = tail(n, j - 1, x)
                assert above <= alpha < below, (n, e, h, j)
                rows.append([n, m, e, h, j, str(above), str(below), float(min(alpha - above, below - alpha))])
    df = pd.DataFrame(rows, columns='n denominator epsilon attempts critical tailAt tailPrevious distance'.split())
    df.to_csv(OUT/'decimal_cutoffs.csv.gz', index=False)
    return dict(decimalPrecision=65, decisions=len(rows), minGap=float(df.distance.min()))


if __name__ == '__main__':
    a = checks()
    print(a)
    (OUT/'numerical_check.json').write_text(json.dumps(a, indent=2))
