"""Small-state reference checks and synthetic whole-decision benchmarks."""
from functools import lru_cache
import math
from model import BASE, OUT, execute, feasible, select, table
import numpy as np
from pathlib import Path
from dynamic import next_state, optimal, edf_values
from itertools import combinations_with_replacement, product
import platform, sys, json
from time import perf_counter_ns
import pandas as pd
sys.path.insert(0, str(BASE/'archive'))
from evidence_iot.packing import reserve


@lru_cache(None)
def brute(demands, t=0):
    if not demands:
        return True
    if any(h < t for h, r in demands):
        return False
    for j, (h, r) in enumerate(demands):
        after = demands[:j] + demands[j + 1:] + (((h, r - 1),) if r > 1 else ())
        if brute(tuple(sorted(after)), t + 1):
            return True
    return False


def flow(z):
    return reserve([(j, h, r) for j, (h, i, r) in enumerate(z)], 0, 1, {j:i for j, (h, i, r) in enumerate(z)})


def brute_z(z):
    return brute(tuple(sorted((h, r) for h, i, r in z)))


def verify():
    counts = dict(multisets=0, feasible=0, batches=0, outcomes=0, drains=0, gatePairs=0)
    Dmax = 4
    types = [(h, r) for h in range(Dmax) for r in range(1, h + 2)]
    for n in range(5):
        for s in combinations_with_replacement(types, n):
            z = [(h, i + 2, r) for i, (h, r) in enumerate(s)]
            ok = brute_z(z)
            assert ok == feasible(z) == (flow(z) is not None)
            counts['multisets'] += 1
            if not ok:
                continue
            counts['feasible'] += 1
            for D in product(range(1, 5), repeat=2):
                for K in product(*[range(d + 1) for d in D]):
                    # Either 0 represents no eligible arrival, or 1..d a candidate.
                    for order in ([0, 1], [1, 0]):
                        dd = D + (4,)*n
                        w, a = select(z, order, K, dd, 0)
                        v = z.copy()
                        ref = []
                        for i in order:
                            tmp = v + [(D[i] - 1, i, K[i])]
                            if K[i] and brute_z(tmp):
                                ref.append(i)
                                v = tmp
                        assert w == sorted(v) and a == ref
                        counts['batches'] += 1
                        for ack in (True, False):
                            if not w:
                                continue
                            r = execute(w.copy(), ack)
                            assert feasible(r, 1) and tuple((h - 1, i, q) for h, i, q in r) == next_state(w, 0, ack)
                            counts['outcomes'] += 1
                        # Drain all outstanding work with all NACKs, preserving identities.
                        tail = w.copy()
                        planned = {i:r for h, i, r in w}
                        actual = {i:0 for i in planned}
                        for t in range(4):
                            if not tail:
                                break
                            assert feasible(tail, t)
                            actual[tail[0][1]] += 1
                            execute(tail, False)
                        assert not tail and planned == actual
                        counts['drains'] += 1
    # Enumerate every deterministic monotone two-retry rule for n=1,...,10.
    from scipy.stats import binom
    for n in range(1, 11):
        for eps, alpha in product([.01, .05, .3], [.025, .1]):
            _, k, _ = table(n, alpha, 'CP', .8, eps, 2)
            for rev in combinations_with_replacement((1, 2, 3), n + 1):
                r = np.array(rev[::-1])
                valid = all(binom.sf(min(np.flatnonzero(r <= j), default=n + 1) - 1, n, 1 - eps**(1/j)) <= alpha for j in [1, 2])
                assert valid == bool(np.all(r >= np.where(k > 0, k, 3)))
                counts['gatePairs'] += 1
    # Independent recursion for short optimal horizons, explicitly drain and
    # enumerate every subset and feasible action. No terminal credit.
    @lru_cache(None)
    def refopt(z, h, K, D, p, rate):
        if not z and h == 0:
            return 0.
        ans = 0.
        for bits in product(range(2) if h else [0], repeat=2):
            wt = math.prod(rate[i] if x else 1 - rate[i] for i, x in enumerate(bits)) if h else 1.
            top = -1.
            for opts in product(*[([0] + list(range(K[i], D[i] + 1)) if x and K[i] else [0]) for i, x in enumerate(bits)]):
                w = tuple(sorted(z + tuple((D[i] - 1, i, b) for i, b in enumerate(opts) if b)))
                if not brute_z(w):
                    continue
                for j in range(-1, len(w)):
                    val = 0.
                    for ack in (False, True):
                        prob = p[w[j][1]] if j != -1 else 0.
                        weight = prob if ack else 1 - prob
                        if not weight:
                            continue
                        after = tuple(sorted((due - 1, i, r - int(a == j)) for a, (due, i, r) in enumerate(w) if a != j or (not ack and r > 1)))
                        if not brute_z(after):
                            val = -1.;break
                        val += weight*(int(ack) + refopt(after, max(0, h - 1), K, D, p, rate))
                    top = max(top, val)
            assert top >= 0.
            ans += wt*top
        return ans
    counts['controlChecks'] = 0
    for D in [(3, 3), (2, 3)]:
        for K in product(*[range(d + 1) for d in D]):
            p = (.89, .72)
            rate = (.25, .55)
            v = optimal(K, D, rate, np.array([p]), 4)[0]
            for h in range(1, 5):
                assert abs(v[h] - refopt((), h, K, D, p, rate)) < 1.e-10
                counts['controlChecks'] += 1
    print(counts, flush=True)
    (OUT/'checks.json').write_text(json.dumps(counts, indent=2) + '\n')


def bench():
    # Feasible time-dense cases, one new job, or two simultaneous arrivals.
    rows = []
    for d in (3, 8, 16, 32, 64):
        for n in sorted({1, d//2, d - 1}):
            z = [(j, j + 2, 1) for j in range(n)]
            D = (d,)*(n + 2)
            K = (1, 1)
            for b in [1, 2]:
                order = list(range(b))

                def simple():
                    w, a = select(z, order, K, D, 0)
                    return a, w[0][1]

                def old():
                    w = z.copy()
                    a = []
                    for i in order:
                        tmp = w + [(d - 1, i, 1)]
                        if flow(tmp) is not None:
                            a.append(i)
                            w = tmp
                    ass = flow(w)
                    return a, next(w[j][1] for j, slots in ass.items() if 0 in slots)
                for me, fn, N in [('EDF', simple, 3000), ('Flow', old, 120 if d <= 16 else 32)]:
                    for _ in range(4):
                        assert fn()[0] == simple()[0]
                    ts = []
                    for j in range(N):
                        start = perf_counter_ns()
                        fn()
                        ts.append((perf_counter_ns() - start)/1e3)
                    rows.append((me, d, n, b, N, *np.percentile(ts, [50, 95, 99])))
    pd.DataFrame(rows, columns='method d active batch trials medianUs p95Us p99Us'.split()).to_csv(OUT/'timing.csv', index=False)
    import scipy, matplotlib
    print('timing complete', flush=True)
    cpu_name = platform.processor()
    info = Path('/proc/cpuinfo')
    if not cpu_name and info.exists():
        cpu_name = next((l.split(':')[1].strip() for l in info.read_text().splitlines()
                         if l.startswith('model name')), 'unspecified')
    env = dict(python=sys.version, os=platform.platform(), numpy=np.__version__,
               pandas=pd.__version__, scipy=scipy.__version__,
               matplotlib=matplotlib.__version__, processor=cpu_name or 'unspecified')
    (OUT/'platform.json').write_text(json.dumps(env, indent=2))


if __name__ == '__main__':
    verify()
    bench()
