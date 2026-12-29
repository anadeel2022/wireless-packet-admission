"""Training comparisons. Locatelli, Gutzeit and Carpentier (ICML 2016),
Algorithm 1 and Eq. (5). The startup count and retry gates belong to this study.
"""
import math
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.stats import binom
from experiment import rollout
from model import OUT, table, law
from network import REF, designs8, T, Eight

THRESHOLD = 1 - .05**(1/3)


def apt(tape, budget, initial=1, threshold=THRESHOLD, tolerance=0., trace=False):
    """One row per probe index. Only the selected next outcome is revealed."""
    m = len(tape[0])
    assert budget >= initial*m and initial >= 1
    n = [initial]*m
    s = [sum(int(tape[j][i]) for j in range(initial)) for i in range(m)]
    def index(i):
        return math.sqrt(n[i])*(abs(s[i]/n[i] - threshold) + tolerance)
    score = list(map(index, range(m)))
    path = []
    for step in range(initial*m, budget):
        i = score.index(min(score))
        if trace:
            path.append(i)
        s[i] += int(tape[n[i]][i])
        n[i] += 1
        score[i] = index(i)
    return n, s, [int(y/x >= threshold) for x, y in zip(n, s)], path


def gap(q, total):
    # Known design gaps, never estimated on the test tapes.
    w = (np.asarray(q) - THRESHOLD)**-2
    raw = total*w/w.sum()
    n = np.floor(raw).astype(int)
    n[np.argsort(n - raw, kind='stable')[:total - sum(n)]] += 1
    assert min(n) >= 3 and n.sum() == total
    return n.tolist()


@lru_cache(None)
def cutoff(n, rule):
    # Only the gate is read. All thresholds are independent of the true p.
    return table(n, .05/8, rule, .9, .05, 3)[1].tolist()


def cs_design(total):
    # Maximize the worst marginal qualification at this exact budget.
    # First pass computes the optimal minimum. A second pass maximizes
    # the product of marginal probabilities at that minimum.
    x = np.arange(total+1)
    from model import lower
    critical = [n+1 if n<3 else int(np.searchsorted(lower(n,.05/8,'CS'),THRESHOLD)) for n in x]
    marginal = binom.sf(np.array(critical)-1,x,np.array(REF)[:,None])
    def optimize(product=False, floor=0.):
        best = np.full(total+1,-1.)
        best[0]=1.
        steps=[]
        for a in marginal:
            possible = x[:,None]-x[None,:]
            prior = best[possible]
            current = prior*a if product else np.minimum(prior,a)
            blocked = (possible<0)|(x<3)|(a<floor)|(prior<0)
            current[blocked]=-1
            steps.append(current.argmax(1))
            best = current.max(1)
        left=total
        n=[]
        for v in steps[::-1]:
            n.append(int(v[left]))
            left-=n[-1]
        assert left==0 and min(n)>=3
        return n[::-1],best[-1]
    best = optimize()[1]
    n,qual = optimize(True,best)
    assert min(marginal[np.arange(len(REF)),n])>=best
    return n


def run(part):
    group, start, names = part
    profile = ('reference', 'stronger', 'weaker')[group]
    p = tuple(round(x + [0., .03, -.03][group], 2) for x in REF)
    budget = sum(names['individual'])
    start_slot = budget - 24
    rows = []
    for seed in range(start, start + 250):
        rng = np.random.default_rng(seed)
        first = rng.random((105, 8))
        arrivals = rng.random((T, 8)) < .70/8
        U = rng.random((T + 2, 8))
        # Extend the common probe stream without changing any old coordinates.
        x = np.vstack((first, rng.random((budget - 105, 8)))) < p
        counts = x.cumsum(0)
        adaptive, success, opened, _ = apt(x.tolist(), budget, 3)
        assert success == [counts[v-1, i] for i,v in enumerate(adaptive)]
        a = [[] for t in range(T - start_slot)]
        for t,i in zip(*[r.tolist() for r in np.nonzero(arrivals[start_slot:])]):
            a[t].append(i)
        a = [v if len(v) <= 1 else sorted(v, key=lambda i:(i-t)%8) for t,v in enumerate(a)]
        pre = arrivals[:start_slot].sum(0)
        generated = arrivals.sum(0)
        for name,n in {**names, 'APT':adaptive}.items():
            s = [int(counts[v-1,i]) for i,v in enumerate(n)]
            assert sum(n) == budget
            # Adaptive counts require a simultaneous-in-time certificate.
            for rule in (('CS',) if name in ('APT','csPlan') else ('CP','CS')):
                K = [cutoff(v,rule)[w] for v,w in zip(n,s)]
                g = Eight(name, p, n)
                record,adm,fail = rollout(g,K,a,U[start_slot:],int(pre.sum()),rule,seed)
                assert record['offered'] == sum(generated)
                for i in range(8):
                    rows.append((profile, name, rule, seed, i, p[i], n[i], s[i], K[i],
                                 int(s[i]/n[i] >= THRESHOLD), pre[i], generated[i], adm[i],
                                 fail[i], adm[i]-fail[i], int(adm[i]>0 and (1-p[i])**K[i]>.05+1.e-13)))
    return rows


def summarize(df):
    rows, pairs, devices = [], [], []
    for prof,x in df.groupby('profile'):
        W = np.random.default_rng(int(x.seed.min())+200).multinomial(1000,np.full(1000,.001),size=2000).astype(float)
        scores, worst = {}, {}
        for (method,rule), v in x.groupby(['design','gate']):
            v = v.sort_values(['seed','device'])
            def array(key):
                return v[key].to_numpy().reshape(1000,8)
            g,y,a = map(array,('offered','delivered','admitted'))
            op = array('k')>0
            serv = y.sum(0)/g.sum(0)
            obs = op.mean(0)
            exact = []
            for i in range(8):
                p = array('p')[0,i]
                n = array('n')[0,i]
                ex = 1-law(n,.05/8,rule,p,.05,3)[0] if method!='APT' else np.nan
                exact.append(ex)
                devices.append([prof, method, rule, i,p,array('n')[:,i].mean(),ex,obs[i],serv[i]])
            key = method, rule
            total = y.sum()/g.sum()
            scores[key] = np.r_[total, (W@y.sum(1))/(W@g.sum(1))]
            # Device 8 is specified by reference quality before outcomes are drawn.
            worst[key] = np.r_[serv[7],(W@y[:,7])/(W@g[:,7])]
            rows.append([prof, method,rule, min(exact),np.prod(exact),min(obs),op.all(1).mean(),
                         array('classified').all(1).mean(),total, y.sum()/(g.sum()-array('train').sum()),
                         min(serv),serv[7],1-y.sum()/a.sum(),array('unsafe').max(1).sum()])
        for k in scores:
            for r in [('individual','CP'),('individual','CS'),('matched','CS'),('csPlan','CS')]:
                if k==r: continue
                entry = [prof,*r,*k]
                for val in [scores,worst]:
                    diff = val[r]-val[k]
                    entry.extend([diff[0],*np.quantile(diff[1:],[.025,.975])])
                pairs.append(entry)
    pd.DataFrame(devices,columns='profile design gate device p meanN exactOpen open service'.split()).to_csv(OUT/'allocation_devices.csv',index=False)
    pd.DataFrame(pairs,columns='profile method rule comparator gate full lo hi device8 lo8 hi8'.split()).to_csv(OUT/'allocation_pairs.csv',index=False)
    frame = pd.DataFrame(rows,columns='profile design gate exactMin exactAll obsMin obsAll empiricalAll full post minDelivery device8 exhaustion unsafeRuns'.split())
    frame.to_csv(OUT/'allocation_summary.csv',index=False)
    print(frame.query("profile=='reference'").round(5).to_string(index=False),flush=True)


def random_designs():
    """Exact design check for 1,000 independent reference vectors per size."""
    result = []
    rng = np.random.default_rng(31563241)
    for m in (2,4,8,16):
        q = np.sort(rng.uniform(.80,.95,(1000,m)),axis=1)[:,::-1]
        n = np.arange(201)
        critical = binom.isf(.05/m,n,THRESHOLD).astype(int)+1
        tail = binom.sf(critical-1,n,THRESHOLD)
        prev = binom.sf(critical-2,n,THRESHOLD)
        assert ((tail <= .05/m)&(prev > .05/m)).all()
        grid = binom.sf(critical-1,n,q[:,:,None])
        grid[:,:,:3] = 0
        assert (grid.max(2)>=.90).all()
        best = (grid>=.90).argmax(axis=2)
        for j,vec in enumerate(q):
            budget = int(best[j].sum())
            equal = [budget//m]*m
            for i in range(budget%m):
                equal[m-i-1] += 1
            for name,allocation in [('individual',best[j]), ('matched',equal),('gap',gap(vec,budget))]:
                nn = np.array(allocation)
                if max(nn)<=n[-1]:
                    x = grid[j,np.arange(m),nn]
                else:
                    x = binom.sf(binom.isf(.05/m,nn,THRESHOLD),nn,vec)
                result.append([m,j,name,budget,x.min(),x.mean(),x.prod(),int(x.min()>=.9),
                               ' '.join(map(str,vec)),' '.join(map(str,allocation))])
    out = pd.DataFrame(result,columns='m profile design total minOpen meanOpen allOpen reaches90 q allocation'.split())
    out.to_csv(OUT/'profile_cases.csv.gz',index=False)
    agg = out.groupby(['m','design']).agg(budget=('total','mean'),minMean=('minOpen','mean'),minMedian=('minOpen','median'),
                allMean=('allOpen','mean'),passes=('reaches90','sum')).reset_index()
    agg.to_csv(OUT/'profile_summary.csv',index=False)
    print(agg.round(4).to_string(index=False))


if __name__=='__main__':
    designs = designs8()
    names = {k:designs[k] for k in ('individual','matched')}
    names['gap'] = gap(REF,sum(names['individual']))
    names['csPlan'] = cs_design(sum(names['individual']))
    parts = [(j,9900000 + j*10000 + 250*i,names) for j in range(3) for i in range(4)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows = [row for x in ex.map(run,parts) for row in x]
    frame = pd.DataFrame(rows,columns='profile design gate seed device p n s k classified train offered admitted failed delivered unsafe'.split())
    frame.to_csv(OUT/'allocation_runs.csv.gz',index=False)
    original = pd.read_csv(OUT/'network_runs.csv.gz').query("design in ('matched','individual')")
    repeated = frame.query("gate=='CP' and design in ('matched','individual')")
    assert np.array_equal(original.values,repeated[original.columns].values)
    summarize(frame)
    random_designs()
