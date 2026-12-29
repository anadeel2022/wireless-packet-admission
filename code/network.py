"""Eight-device qualification-cost study using the common EDF policy."""
import math
from model import OUT, law, table
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from experiment import rollout
REF = (.95, .92, .90, .88, .86, .84, .82, .80)
ALPHA = .05/len(REF)
T = 1200


def first_open(p):
    return next(n for n in range(3, 513) if 1 - law(n, ALPHA, 'CP', p, .05, 3)[0] >= .9)


def designs8():
    n = [first_open(x) for x in REF]
    base, extra = divmod(sum(n), 8)
    # Favor the weakest in the tie, so the balanced baseline receives the
    # largest possible weakest-link opening probability at this quota pair.
    balanced = [base]*(8 - extra) + [base + 1]*extra
    return {'individual':n, 'equal90':[max(n)]*8, 'equalNear':[math.ceil(sum(n)/8)]*8, 'matched':balanced}


class Eight:
    # Heterogeneous quotas with all remaining probes paid in production.
    def __init__(self, name, p, n):
        self.m = 8
        self.p = p
        self.F = sum(n) - 24
        self.T = T
        self.shift = ()
        self.name = name
        self.eps = .05
        self.d = 3


def run_part(part):
    group, start, names = part
    profile = ('reference', 'stronger', 'weaker')[group]
    p = tuple(round(x + [0., .03, -.03][group], 2) for x in REF)
    rows = []
    for seed in range(start, start + 250):
        rng = np.random.default_rng(seed)
        success = np.cumsum(rng.random((105, 8)) < np.array(p), axis=0)
        arrivals = rng.random((T, 8)) < .70/8
        U = rng.random((T + 2, 8))
        raw = [[] for t in range(T)]
        for t, i in zip(*[x.tolist() for x in np.nonzero(arrivals)]):
            raw[t].append(i)
        for title, n in names.items():
            g = Eight(title, p, n)
            S = [int(success[b - 1, i]) for i, b in enumerate(n)]
            K = [int(table(b, ALPHA, 'CP', p[i], .05, 3)[1][S[i]]) for i, b in enumerate(n)]
            a = raw[g.F:]
            a = [v if len(v) <= 1 else sorted(v, key=lambda i:(i - t)%8) for t, v in enumerate(a)]
            pre = arrivals[:g.F].sum(0)
            v, adm, fail = rollout(g, K, a, U[g.F:], int(pre.sum()), 'CP', seed)
            generated = arrivals.sum(0)
            assert v['offered'] == generated.sum()
            for i in range(8):
                rows.append([profile, title, seed, i, p[i], n[i], S[i], K[i], pre[i], generated[i], adm[i], fail[i], adm[i] - fail[i], int(K[i] > 0 and (1 - p[i])**K[i] > .05 + 1.e-13 and adm[i] > 0)])
    return rows


if __name__ == '__main__':
    names = designs8()
    parts = [(j, 9900000 + j*10000 + 250*i, names) for j in range(3) for i in range(4)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = [row for x in ex.map(run_part, parts) for row in x]
    df = pd.DataFrame(rows, columns='profile design seed device p n s k train offered admitted failed delivered unsafe'.split())
    df.to_csv(OUT/'network_runs.csv.gz', index=False)
    table8 = []
    pairs = []
    dev = []
    for profile, x in df.groupby('profile'):
        W = np.random.default_rng(int(x.seed.min()) + 200).multinomial(1000, np.full(1000, .001), size=2000).astype(float)
        scores = {}
        for name, y in x.groupby('design'):
            counts = y.groupby('seed')[['offered', 'delivered', 'admitted', 'failed', 'train']].sum()
            d = counts.delivered.to_numpy()
            g = counts.offered.to_numpy()
            scores[name] = np.r_[sum(d)/sum(g), (W @ d)/(W @ g)]
            ae = []
            real = []
            svc = []
            for i, z in y.groupby('device'):
                n = int(z.n.iloc[0])
                p = z.p.iloc[0]
                ae.append(1 - law(n, ALPHA, 'CP', p, .05, 3)[0])
                real.append((z.k > 0).mean())
                svc.append(z.delivered.sum()/z.offered.sum())
                dev.append([profile, name, i, n, p, ae[-1], real[-1], svc[-1]])
            table8.append([profile, name, sum(names[name]), T + 24 - sum(names[name]), min(ae), np.prod(ae), min(real),
                           sum(d)/sum(g), sum(d)/(sum(g) - counts.train.sum()), min(svc), sum(d)/len(d), y.groupby('seed').unsafe.max().sum()])
        for other in ['equal90', 'equalNear', 'matched']:
            diff = scores['individual'] - scores[other]
            pairs.append([profile, other, diff[0], *np.quantile(diff[1:], [.025, .975])])
    final = pd.DataFrame(table8, columns='profile design probes H minOpen allOpen observedMin full post worstService mean unsafeRuns'.split())
    final.to_csv(OUT/'network.csv', index=False)
    pd.DataFrame(dev, columns='profile design i n p a observed service'.split()).to_csv(OUT/'network_devices.csv', index=False)
    pd.DataFrame(pairs, columns='profile comparator difference lo hi'.split()).to_csv(OUT/'network_pairs.csv', index=False)
    print(final.round(5).to_string(index=False))
