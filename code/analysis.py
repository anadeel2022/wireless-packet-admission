"""Compute exact laws, full horizon, robust control values, and block bounds."""
from dynamic import bracket, design_values, edf_kernel, edf_mean, edf_values, mixture, robust
from model import METHODS, OUT, table
import numpy as np
from time import perf_counter
from experiment import designs
import pandas as pd
from scipy.special import rel_entr


def kl(x, y):
    return rel_entr(x, y) + rel_entr(1 - x, 1 - y)


def inverse(count, p, theta, alpha):
    if p <= theta:
        return alpha
    low = np.full(np.shape(count), alpha)
    high = np.ones_like(low)
    value = count*kl(p, theta)
    for _ in range(54):
        mid = .5*(low + high)
        ok = kl(mid, alpha) <= value
        high = np.where(ok, high, mid)
        low = np.where(ok, mid, low)
    return high


def info():
    gates = []
    hist = []
    archive = [(f'old{rate}', (.90, .83), (.3, .3), (3, 3), rate, 8, 130) for rate in (.03, .35, .70)]
    archive += [('oldHet', (.92, .78), (.55, .35), (2, 3), .35, 8, 130)]
    for case, P, E, D, rate, n, T in archive + [(g.name, g.p, (g.eps,)*2, (g.d,)*2, g.rate, g.n, g.T) for g in designs() if g.family < 10 and not g.shift]:
        F = 2*(n - 3)
        for i, (p, e, d) in enumerate(zip(P, E, D)):
            th = 1 - e**(1/d)
            t = np.minimum(np.arange(T), F)
            rr = 3 + (t + 1 - i)//2
            alone = 3 + t
            u, v = [np.broadcast_to(inverse(b, p, th, .025), (T,)) for b in (rr, alone)]
            for method in METHODS:
                L, K, w = table(n, .025, method, p, e, d)
                a = sum(w[K > 0])
                for s, k in enumerate(K):
                    hist.append((case, i, method, s, n, p, e, d, L[s], k, (1 - p)**k if k else None, w[s], w[s]/a if k else None))
                if method not in ('CP', 'CS'):
                    continue
                assert a <= u[-1] + 1.e-10
                gates.append([case, i, method, p, e, d, n, th, u[-1], v[-1], a, rate*sum(1 - u), rate*sum(1 - v), rate*(F + (T - F)*(1 - u[-1])), rate*(F + (T - F)*(1 - a)), sum(w[L > p]), sum(w[(K > 0)&((1 - p)**K > e + 1e-13)])])
    pd.DataFrame(gates, columns='scenario device method p eps d n theta rrUpper aloneUpper open rrLossLB aloneLossLB fixedLossLB meanLost missCoverage unsafeGate'.split()).to_csv(OUT/'information.csv', index=False)
    pd.DataFrame(hist, columns='scenario device method s n p eps d L K risk probability probGivenOpen'.split()).to_csv(OUT/'gate_laws.csv', index=False)
    grid = []
    for n in range(1, 261):
        for e in (.30, .10, .05, .01, .001):
            for method in ('CS', 'CP'):
                for p in (.90, .83, .95):
                    l, k, w = table(n, .025, method, p, e, 3)
                    grid.append((n, e, p, method, (1 - l[-1])**3, min(np.flatnonzero(k), default=-1), sum(w[k > 0])))
    pd.DataFrame(grid, columns='n eps p method minEps minSuccess open'.split()).to_csv(OUT/'sample_grid.csv', index=False)
    delta = []
    for alpha in (.005, .025, .05):
        for s, (l, k) in enumerate(zip(*table(8, alpha, 'CS', .90, .30, 3)[:2])):
            delta.append((2*alpha, s, l, k))
    pd.DataFrame(delta, columns='delta s L K'.split()).to_csv(OUT/'plateau.csv', index=False)


def compute():
    p = (.90, .83)
    D = (3, 3)
    curves = []
    for rate in (.10, .35, .70):
        for e in (.05, .01):
            for n in range(3, 259):
                for me in METHODS:
                    a, b = design_values(n, p, e, D, (rate,)*2, 512, me)
                    curves.append([rate, e, n, me, 512 - 2*(n - 3), a, b, a/(1024*rate), b/(1024*rate)])
    df = pd.DataFrame(curves, columns='rate eps n method H greedy envelope greedyShare envelopeShare'.split())
    df.to_csv(OUT/'training.csv', index=False)
    df.loc[df.groupby(['rate', 'eps', 'method']).greedy.idxmax()].to_csv(OUT/'best_greedy.csv', index=False)
    df.loc[df.groupby(['rate', 'eps', 'method']).envelope.idxmax()].to_csv(OUT/'best_envelope.csv', index=False)
    print('curves ready', flush=True)
    steps = []
    for n in (8, 64):
        for me in METHODS:
            for e in np.geomspace(.001, .50, 201):
                a, b = design_values(n, p, float(e), D, (.35, .35), 512, me)
                steps.append((n, me, e, a/358.4, b/358.4))
    pd.DataFrame(steps, columns='n method eps greedyShare envelopeShare'.split()).to_csv(OUT/'target.csv', index=False)
    rows = []
    for g in designs():
        if g.family >= 10 or g.shift or g.d > 3:
            continue
        for m in METHODS:
            H = g.T - g.F
            val = edf_mean(g.n, g.p, (g.eps,)*2, D, (g.rate,)*2, H, m)
            rows.append((g.name, m, val, val/(2*g.rate*g.T), val/(2*g.rate*H)))
    pd.DataFrame(rows, columns='scenario method mean service postService'.split()).to_csv(OUT/'exact_greedy.csv', index=False)
    rows = []
    for rate in (.03, .35, .70):
        for B in (1, 2, 4, 6, 12, 24, 40, 60, 120):
            laws = list(mixture(8, p, (.30, .30), D, 'CS'))
            t = []
            for _ in range(7):
                edf_values.cache_clear()
                start = perf_counter()
                a = sum(w*bracket(K, D, p, (rate, rate), 120, B) for K, w in laws)
                t.append((perf_counter() - start)*1000)
            exact = edf_mean(8, p, (.30, .30), D, (rate,)*2, 120, 'CS')
            assert a[1] - 1.e-8 <= exact <= a[2] + 1.e-8
            rows.append([rate, B, *a, exact, np.median(t), sum(len(edf_kernel(k, D, p, (rate, rate))[1][0]) for k, _ in laws)])
    pd.DataFrame(rows, columns='rate length emptyLower lower upper full medianMs states'.split()).to_csv(OUT/'blocks.csv', index=False)
    decision = []
    for rate, e, n in [(x, .05, 64) for x in (.10, .35, .70)] + [(.35, .01, 64), (.35, .01, 128), (.35, .05, 32)]:
        start = perf_counter()
        vals = robust(n, p, e, D, (rate,)*2, 512)
        decision.append([rate, e, n, *vals, perf_counter() - start])
        print(decision[-1], flush=True)
    pd.DataFrame(decision, columns='rate eps n mass coverage greedy nominal achieved coveredLower envelope seconds'.split()).to_csv(OUT/'robust.csv', index=False)


if __name__ == '__main__':
    info()
    compute()
