"""Paired Bernoulli experiments with uncensored deadline drain and seed-level intervals."""
from model import METHODS, OUT, execute, feasible, select, table
import numpy as np
import pandas as pd
from dataclasses import dataclass, asdict
from concurrent.futures import ProcessPoolExecutor


@dataclass(frozen=True)
class Design:
    name: str
    family: int
    p: tuple = (.90, .83)
    n: int = 64
    eps: float = .05
    d: int = 3
    rate: float = .35
    T: int = 512
    shift: tuple = ()
    reps: int = 1000
    denom: int = 0

    @property
    def m(self):
        return len(self.p)

    @property
    def alpha(self):
        return .05/(self.denom or self.m)

    @property
    def F(self):
        return self.m*(self.n - 3)

    @property
    def start(self):
        return 8100000 + self.family*10000


def designs():
    a = [Design('loose', 0, n=8, eps=.30, T=130),
       Design('sparse', 1, rate=.10), Design('main', 1), Design('heavy', 1, rate=.70),
       Design('strict', 2, eps=.01), Design('more', 3, eps=.01, n=128),
       Design('boundary', 4, p=(.65, .64)), Design('infeasible', 5, p=(.65, .62)),
       Design('deep', 6, p=(.94, .87), eps=.001, d=5),
       Design('drop', 1, shift=(.70, .63))]
    for m in (2, 4, 8, 16, 32, 64):
        for mode in ('fixed', 'constant', 'stress'):
            a.append(Design(mode + str(m), m + 10, p=(.90,)*m, n=32, d=5, rate=.15 if mode == 'stress' else .70/m,
                            T=29*m + 240, reps=300, denom=64 if mode == 'constant' else 0))
    return a


def rollout(g, K, arr, U, training, method, seed):
    # Admission and service selection never see U or p. p is used only for ACKs and scoring.
    m = g.m
    D = [g.d]*m
    H = g.T - g.F
    z = []
    admitted = [0]*m
    failed = [0]*m
    closed = capacity = attempts = early = busy_max = 0
    seen = bad = preA = postA = preF = postF = preB = postB = 0
    switch = H//2 if g.shift else H + g.d
    drained = cross = 0
    # A job's birth slot is recoverable from its deadline and device.
    for t in range(H + g.d - 1):
        a = arr[t] if t < H else []
        seen += len(a)
        if a:
            cl = sum(not K[i] for i in a)
            closed += cl
            z, accepted = select(z, a, K, D, t)
            capacity += len(a) - len(accepted) - cl
            for i in accepted:
                admitted[i] += 1
                if t >= switch:
                    postA += 1
                    postB += int((1 - g.shift[i])**K[i] > g.eps + 1e-13)
                elif t + g.d <= switch:
                    preA += 1
                    preB += int((1 - g.p[i])**K[i] > g.eps + 1e-13)
                else:
                    cross += 1
        if z:
            busy_max = max(busy_max, len(z))
            due, i, r = z[0]
            assert due >= t and 1 <= r <= K[i]
            attempts += 1
            ack = U[t, i] < (g.p[i] if t < switch else g.shift[i])
            if ack and r > 1:
                early += 1
            if not ack and r == 1:
                failed[i] += 1
                if due < switch:
                    preF += 1
                if due - g.d + 1 >= switch:
                    postF += 1
            if t >= H:
                drained += 1
            execute(z, ack)
            assert feasible(z, t + 1)
    A = sum(admitted)
    F = sum(failed)
    assert not z and seen == closed + capacity + A and A == preA + postA + cross
    counts = dict(scenario=g.name, method=method, seed=seed, offered=training + seen, training=training, post=seen, closed=closed,
                capacity=capacity, admitted=A, failed=F, delivered=A - F, attempts=attempts, earlyACK=early, drainAttempts=drained,
                shortfall=0, maxActive=busy_max, anyClosed=int(0 in K), nClosed=K.count(0), m=m, allClosed=int(not any(K)),
                unsafe=preB if not g.shift else None, anyUnsafe=int(preB > 0) if not g.shift else None, preA=preA, postA=postA,
                preF=preF, postF=postF, preBad=preB, postBad=postB, straddle=cross)
    return counts, admitted, failed


def simulate(g):
    rows = []
    perlink = []
    m = g.m
    H = g.T - g.F
    tables = {(method, i):table(g.n, g.alpha, method, g.p[i], g.eps, g.d) for method in METHODS for i in range(m)}
    methods = METHODS if m == 2 and g.family < 10 else ('CS', 'CP', 'True')
    for seed in range(g.start, g.start + g.reps):
        rng = np.random.default_rng(seed)
        X = rng.random((g.n, m)) < np.array(g.p)
        S = X.sum(axis=0)
        train = int(rng.binomial(g.F*m, g.rate))
        aj = rng.random((H, m)) < g.rate
        U = rng.random((H + g.d - 1, m))
        arr = [[] for t in range(H)]
        for t, i in zip(*[x.tolist() for x in np.nonzero(aj)]):
            arr[t].append(i)
        for t, a in enumerate(arr):
            if len(a) > 1:
                a.sort(key=lambda i:(i - t)%m)
        for method in methods:
            L = [tables[method, i][0][s] for i, s in enumerate(S)]
            K = [int(tables[method, i][1][s]) for i, s in enumerate(S)]
            result, A, fail = rollout(g, K, arr, U, train, method, seed)
            result['missCoverage'] = int(any(l > p + 1.e-13 for l, p in zip(L, g.p))) if method in ('CS', 'CP') else None
            rows.append(result)
            for i, k in enumerate(K):
                perlink.append((g.name, method, seed, i, S[i], L[i], k, (1 - g.p[i])**k if k else None, A[i], fail[i], int(aj[:, i].sum())))
    path = OUT/'runs'
    pd.DataFrame(rows).to_csv(path/(g.name + '.csv.gz'), index=False)
    pd.DataFrame(perlink, columns='scenario method seed device successes lower floor initialRisk admitted failed postOffered'.split()).to_csv(path/(g.name + '_devices.csv.gz'), index=False)
    return g.name


def summarize(des):
    main = []
    intervals = []
    bydev = []
    measures = {'service':('delivered', 'offered'), 'postService':('delivered', 'post'), 'admission':('admitted', 'offered'),
              'exhaustion':('failed', 'admitted'), 'unsafeShare':('unsafe', 'admitted'), 'closedShare':('nClosed', 'm'),
              'rateEarly':('preF', 'preA'), 'rateLate':('postF', 'postA'), 'badEarly':('preBad', 'preA'), 'badLate':('postBad', 'postA')}
    for g in des:
        data = pd.read_csv(OUT/'runs'/(g.name + '.csv.gz'))
        unit = pd.read_csv(OUT/'runs'/(g.name + '_devices.csv.gz'))
        rng = np.random.default_rng(g.start + 2900000)
        W = rng.multinomial(g.reps, np.full(g.reps, 1/g.reps), size=2000).astype(float)

        def calc(x, meas, bkey):
            cols = list(dict.fromkeys(k for pair in meas.values() for k in pair))
            val = x[cols].to_numpy(float)
            aggs = np.vstack([val.sum(0), W @ val])
            with np.errstate(invalid='ignore', divide='ignore'):
                res = {k:aggs[:, cols.index(num)]/aggs[:, cols.index(den)] for k, (num, den) in meas.items()}
            for k, v in res.items():
                ok = v[1:][np.isfinite(v[1:])]
                lo, hi = np.quantile(ok, [.025, .975]) if len(ok) else (np.nan, np.nan)
                bkey.update({k:v[0], k + 'Lo':lo, k + 'Hi':hi, k + 'N':len(ok)})
            return res
        boot = {}
        for method, x in data.groupby('method'):
            x = x.sort_values('seed')
            assert x.seed.tolist() == list(range(g.start, g.start + g.reps))
            row = dict(scenario=g.name, method=method, seeds=len(x))
            row.update(x.drop(columns=['scenario', 'method', 'seed', 'maxActive']).sum(min_count=1).to_dict())
            row['peak'] = x.maxActive.max()
            boot[method] = calc(x, measures, row)
            main.append(row)
        if g.family < 10:
            for (i, me), x in unit.groupby(['device', 'method']):
                x = x.sort_values('seed')
                row = dict(scenario=g.name, device=i, method=me, closed=(x.floor == 0).sum(), adm=x.admitted.sum(), fail=x.failed.sum())
                x['delivered'] = x.admitted - x.failed
                calc(x, dict(exhaustion=('failed', 'admitted'), postService=('delivered', 'postOffered')), row)
                bydev.append(row)
        for other in boot:
            if other == 'CP':
                continue
            for metric in ('service', 'postService', 'admission', 'exhaustion', 'unsafeShare'):
                diff = boot['CP'][metric] - boot[other][metric]
                ok = diff[1:][np.isfinite(diff[1:])]
                if len(ok):
                    lo, hi = np.quantile(ok, [.025, .975])
                    intervals.append([g.name, 'CP', other, metric, diff[0], lo, hi, len(ok)])
    pd.DataFrame(main).to_csv(OUT/'aggregate.csv', index=False)
    pd.DataFrame(bydev).to_csv(OUT/'by_device.csv', index=False)
    pd.DataFrame(intervals, columns='scenario first second metric difference lo hi valid'.split()).to_csv(OUT/'paired.csv', index=False)


if __name__ == '__main__':
    (OUT/'runs').mkdir(exist_ok=True)
    des = designs()
    pd.DataFrame([dict(**asdict(g), F=g.F, alpha=g.alpha, seed_start=g.start, seed_end=g.start + g.reps - 1) for g in des]).to_csv(OUT/'designs.csv', index=False)
    with ProcessPoolExecutor(max_workers=5) as pool:
        for s in pool.map(simulate, des):
            print(s, flush=True)
    summarize(des)
