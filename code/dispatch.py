"""Deng et al. (2017, Sec. VI-B) and Tsanikidis & Ghaderi (2023,
Eqs. 4, 10, 14-16) on a single radio. See COMPARISONS.md for all adaptations."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math
import numpy as np
import pandas as pd
from model import OUT, select, feasible, table
from network import REF, designs8
from policy import REF as TWO
from itertools import product

def famix(weights):
    """Descending, strictly positive schedule weights. Return a full probability vector."""
    assert weights and weights[-1] > 0
    s = 0.
    for j,v in enumerate(weights):
        trial = s + 1/v
        if j > v*trial:
            break
        s = trial
        count = j+1
    c = (count-1)/s
    return [max(0.,1-c/v) if j<count else 0. for j,v in enumerate(weights)]


def choose(jobs, t, p, debt, policy, u, guarded):
    """jobs sorted by (absolute last slot, device, retries left). Jobs use distinct (due,i)."""
    if len(jobs) == 1:
        return 0,1
    # The first tight prefix must receive service. A later one is then covered too.
    limit = jobs[-1][0]
    if guarded:
        w = 0
        for due,i,r in jobs:
            w += r
            if w == due-t+1:
                limit = due
                break
    js = []
    mask = 0
    for j,(due,i,_) in enumerate(jobs):
        if due>limit: break
        if not (mask >> i)&1:
            js.append(j)
            mask |= 1<<i
    if policy == 'EDF' or len(js)==1:
        return 0,len(js)
    if policy=='LLDF':
        j = max(js,key=lambda k:(debt[jobs[k][1]]*p[jobs[k][1]]/(jobs[k][0]-t+1),-jobs[k][1]))
        return j,len(js)
    assert policy=='FAMIX'
    weights = [(p[jobs[j][1]]*debt[jobs[j][1]],j) for j in js if debt[jobs[j][1]]>0 and p[jobs[j][1]]>0]
    if not weights: return 0,len(js)  # zero-weight convention
    weights.sort(key=lambda v:-v[0])
    probs = famix([v for v,j in weights])
    mass=0.
    for a,(w,j) in zip(probs,weights):
        mass += a
        if u < mass: return j,len(js)
    assert mass>1-1e-11
    return weights[max(i for i,x in enumerate(probs) if x>0)][1],len(js)


def admission_order(x, policy, p, debt, K, D, rng):
    # Extension only. Repeatedly draw a priority among eligible simultaneous arrivals.
    candidates = sorted((D[i]-1,i,K[i]) for i in x if K[i])
    output=[]
    while candidates:
        j,_ = choose(candidates,0,p,debt,policy,rng.random(),False)
        output.append(candidates.pop(j)[1])
    return output


def trial(policy, guarded, p, prior, workload, D, K, r, arr, ack, u, G, rank=None):
    """Traffic and ACK outcomes are separate from probabilities used by the policy.
    Only the selected ACK is revealed. Absolute t=0 here is the first service slot."""
    m = len(D)
    Y = [0]*m
    A = [0]*m
    fail = expired = unsafe = attempts = choices = changed = 0
    jobs = []
    debt = [0.]*m
    target = r*workload/m
    for t,x in enumerate(arr):
        if x:
            if guarded:
                order = admission_order(x,policy,prior,debt,K,D,rank) if rank is not None and len(x)>1 else x
                jobs,accepted = select(jobs,order,K,D,t)
                for i in accepted:
                    A[i] += 1
                    unsafe += (1-p[i])**K[i] > .05+1.e-13
            else:
                jobs.extend((t+D[i]-1,i,0) for i in x)
                jobs.sort()
        hit=-1
        if jobs:
            j,count = choose(jobs,t,prior,debt,policy,u[t],guarded)
            choices += count>=2
            changed += j!=0
            attempts += 1
            due,i,left = jobs[j]
            assert due>=t
            if ack[t][i]:
                Y[i]+=1
                hit=i
                jobs.pop(j)
            elif guarded:
                if left==1:
                    fail += 1
                    jobs.pop(j)
                else:
                    jobs[j] = (due,i,left-1)
            if guarded:
                assert feasible(jobs,t+1)
            else:
                while jobs and jobs[0][0]==t:
                    expired+=1
                    jobs.pop(0)
        # All post-training offered packets contribute to flow objectives.
        # Causal convention: choose with beginning-of-slot debt, update at slot end.
        if policy=='LLDF':
            if hit>=0: debt[hit] = max(0.,debt[hit]-1.)
            for i in range(m): debt[i]+=target
        elif policy=='FAMIX':
            for i in x: debt[i]+=r
            if hit>=0: debt[hit] = max(0.,debt[hit]-1.)
    assert not jobs
    post = sum(map(len,arr))
    assert sum(Y)+(fail if guarded else expired) == (sum(A) if guarded else post)
    assert sum(A)<=post<=sum(G)
    return (*[sum(G),post,sum(Y),sum(A) if guarded else None,fail if guarded else None,
              unsafe if guarded else None,expired if not guarded else None,attempts,choices,changed],
            *Y,*([0]*(8-m)),*G,*([0]*(8-m)))


def cases():
    for j,p in enumerate([TWO,(.93,.87),(.88,.80)]):
        yield ('two'+str(j),p,(3,3),.70,(32,52),512,9600000+10000*j,.8)
    n = tuple(designs8()['individual'])
    for j,rate in enumerate([.28,.70,1.40]):
        for name,d in [('tight',(3,)*8),('mixed',(3,5,7,3,5,7,3,5))]:
            yield (name+str(j),REF,d,rate,n,1200,9900000,.8)
    # Same random tapes under changes to the delivery-ratio target.
    for ratio in (.5,.95):
        yield ('ratio'+str(int(100*ratio)),REF,(3,5,7,3,5,7,3,5),1.4,n,1200,9900000,ratio)


def simulate(chunk):
    (case,p,d,rate,n,T,first,ratio),block = chunk
    m = len(p)
    F = sum(n)-3*m
    gates = [table(b,.05/m,'CP',.9,.05,h)[1].tolist() for b,h in zip(n,d)]
    result = []
    for seed in range(first+block*100, first+block*100+100):
        rng = np.random.default_rng(seed)
        X = rng.random((514 if m==2 else 105,m))
        S = [int((X[:b,i]<p[i]).sum()) for i,b in enumerate(n)]
        K = [k[s] for k,s in zip(gates,S)]
        empirical = tuple(s/b for s,b in zip(S,n))
        raw = rng.random((T,m))<rate/m
        G = raw.sum(0).tolist()
        outcomes = (rng.random((T+max(d)-1,m)) < p)[F:].tolist()
        u = np.random.default_rng(seed+23100000).random(len(outcomes)).tolist()
        arr=[[] for t in range(len(outcomes))]
        for t,i in zip(*[z.tolist() for z in np.nonzero(raw[F:])]):
            arr[t].append(i)
        for t,x in enumerate(arr):
            if len(x)>1: x.sort(key=lambda i:(i-t)%m)
        for guarded,info in [(True,'sample'),(False,'known'),(False,'sample'),(True,'design'),(True,'ranked')]:
            prior = dict(sample=empirical, ranked=empirical, known=p, design=REF if m==8 else TWO)[info]
            for policy in ('EDF','LLDF','FAMIX'):
                if policy=='EDF' and info not in ('known','sample'):continue
                if policy=='EDF' and not guarded and info=='sample':continue
                rng_rank=np.random.default_rng(seed+26100000) if info=='ranked' else None
                stats=trial(policy,guarded,p,prior,rate,d,K,ratio,arr,outcomes,u,G,rng_rank)
                result.append((case,seed,ratio,m,rate,policy,guarded,'none' if policy=='EDF' else info,*stats))
    return result


def run():
    rows = []
    jobs = [(c,b) for c in cases() for b in range(10)]
    with ProcessPoolExecutor(max_workers=5) as ex:
        for j,x in enumerate(ex.map(simulate,jobs)):
            rows.extend(x)
            if j%10==9: print('Finished',jobs[j][0][0],flush=True)
    terms = 'case seed ratio m load policy guarded info generated post delivered admitted failed unsafe expired attempts choices changed'.split()
    df = pd.DataFrame(rows,columns=terms+[f'{k}{i+1}' for k in ('Y','G') for i in range(8)])
    df.to_csv(OUT/'dispatch_runs.csv.gz',index=False)
    entries = list(cases())
    pd.DataFrame(entries,columns='case p deadlines load n T first target'.split()).to_csv(OUT/'dispatch_cases.csv',index=False)
    return df


def summarize(df):
    ctrl = pd.read_csv(OUT/'control_runs.csv.gz').query("design=='free05'")
    net = pd.read_csv(OUT/'network_runs.csv.gz').query("profile=='reference' and design=='individual'")
    summary, contrasts, by_device = [],[],[]
    for name,x in df.groupby('case'):
        m = int(x.m.iloc[0])
        x = x.sort_values('seed')
        W = np.random.default_rng(int(x.seed.min())+30000).multinomial(1000,[1/1000]*1000,size=2000).astype(float)
        rates = {}
        first = np.sort(x.seed.unique())
        for (policy,guard,info),v in x.groupby(['policy','guarded','info']):
            assert (v.seed.values==first).all()
            if name=='tight1' and guard and policy=='EDF':
                ref=net.groupby('seed').sum(numeric_only=True)
                for col,a in [('generated','offered'),('delivered','delivered'),('admitted','admitted'),('failed','failed')]:
                    assert (v[col].values==ref[a].values).all()
            g,y,post = [v[k].to_numpy(float) for k in ('generated','delivered','post')]
            def paired(numer):
                return np.r_[numer.sum()/g.sum(),(W@numer)/(W@g)]
            score = paired(y)
            rates[policy,guard,info]=score
            services = []
            def frac(z): return z.sum()/g.sum()
            for j in range(1,m+1):
                share=v['Y'+str(j)].sum()/v['G'+str(j)].sum()
                services.append(share)
                by_device.append([name,policy,guard,info,j,share])
            entry = [name,policy,guard,info,score[0], *np.quantile(score[1:],[.025,.975]),y.sum()/post.sum(),min(services),
                     frac(v.admitted) if guard else None,v.failed.sum()/v.admitted.sum() if guard else None,
                     int((v.unsafe>0).sum()) if guard else None, frac(v.expired) if not guard else None,
                     v.attempts.sum()/len(v),v.choices.sum()/v.attempts.sum(),v.changed.sum()/v.attempts.sum()]
            summary.append(entry)
        if m==2:
            b = ctrl[ctrl.seed.isin(first)].sort_values('seed')
            assert (b.seed.values==first).all() and ((b.G1+b.G2).values==g).all()
            opt = paired(b.delivered.to_numpy(float))
            rates['DP',True,'design']=opt
            summary.append([name,'DP',True,'design',opt[0],*np.quantile(opt[1:],[.025,.975]),
                            b.delivered.sum()/post.sum(),min(b.Y1.sum()/b.G1.sum(),b.Y2.sum()/b.G2.sum()),
                            (b.A1.sum()+b.A2.sum())/g.sum(), b.failures.sum()/(b.A1.sum()+b.A2.sum()),
                            int((b.unsafe>0).sum()),None,None,None,None])
        for k,s in rates.items():
            for base in [('EDF',True,'none'),('EDF',False,'none'),('DP',True,'design')]:
                if base not in rates or k==base:continue
                diff = rates[base]-s
                contrasts.append([name, *base, *k, diff[0],*np.quantile(diff[1:],[.025,.975])])
    pd.DataFrame(summary,columns='case policy guarded info full lo hi post worst admit exhaustion unsafeRuns expiry attempts choiceRate changeRate'.split()).to_csv(OUT/'dispatch_summary.csv',index=False)
    pd.DataFrame(contrasts,columns='case base protected basis comparator guarded info diff lo hi'.split()).to_csv(OUT/'dispatch_pairs.csv',index=False)
    pd.DataFrame(by_device,columns='case policy guarded info device delivery'.split()).to_csv(OUT/'dispatch_devices.csv',index=False)


if __name__=='__main__':
    summarize(run())
