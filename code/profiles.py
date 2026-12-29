"""Random reference vectors with heterogeneous estimation errors and fresh radio tapes."""
import numpy as np
import pandas as pd
from model import OUT,select,execute,feasible,table
from scipy.stats import binom
from allocation import THRESHOLD
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache


@lru_cache(None)
def rule(n,m):
    k=table(n,.05/m,'CP',.9,.05,3)[1].tolist()
    return k,next((i for i,v in enumerate(k) if v),n+1)


def simulate(arg):
    m,begin,systems=arg
    rows=[]
    T=2400
    for idx, (vec,designs) in enumerate(systems,begin):
        seed=42900000+m*10000+idx
        rng=np.random.default_rng(seed)
        err=rng.uniform(-.03,.03,m)
        p=np.asarray(vec)+err
        x=rng.random((max(max(v) for v in designs.values()),m))
        success=np.cumsum(x<p,axis=0)
        raw=rng.random((T,m))<.70/m
        ack=(rng.random((T+2,m))<p).tolist()
        F=sum(designs['individual'])-3*m
        assert 0<=F<T
        a=[[] for _ in range(T-F+2)]
        for t,i in zip(*[v.tolist() for v in np.nonzero(raw[F:])]):
            a[t].append(i)
        for t,v in enumerate(a):
            if len(v)>1:v.sort(key=lambda i:(i-t)%m)
        D=(3,)*m
        for method,n in designs.items():
            assert F==sum(n)-3*m
            s=[int(success[b-1,i]) for i,b in enumerate(n)]
            K=[rule(b,m)[0][s[i]] for i,b in enumerate(n)]
            prob=binom.sf([rule(b,m)[1]-1 for b in n],n,p)
            assert np.isfinite(prob).all()
            num=[0]*m
            total=attempts=fail=unsafe=0
            jobs=[]
            for t,order in enumerate(a):
                if order:
                    jobs,accepted=select(jobs,order,K,D,t)
                    total+=len(accepted)
                    for i in accepted:
                        unsafe+=int((1-p[i])**K[i]>.05+1.e-13)
                if jobs:
                    due,i,r=jobs[0]
                    hit=ack[t+F][i]
                    num[i]+=hit
                    attempts+=1
                    fail+=int(not hit and r==1)
                    execute(jobs,hit)
                    assert feasible(jobs,t+1)
            assert not jobs and sum(num)+fail==total
            rows.append([m,idx,seed,method,F,int(raw.sum()),int(raw[F:].sum()),total,sum(num),fail,int(unsafe>0),
                         int(raw[:,-1].sum()),num[-1],min(prob),np.prod(prob),min(p),int(np.argmin(p)==m-1),
                         *[' '.join(map(str,r)) for r in (p,n,s,K)]])
    return rows


def summarize(df):
    summary=[]
    contrast=[]
    for m,z in df.groupby('m'):
        W=np.random.default_rng(42900000+m*10000+5000).multinomial(1000,[.001]*1000,size=2000).astype(float)
        out={}
        for name,v in z.groupby('design'):
            v=v.sort_values('profile')
            assert np.array_equal(v.profile.values,np.arange(1000))
            val=[]
            for u,h in [('Y','G'),('Ylast','Glast'),('minOpen',None),('allOpen',None)]:
                y=v[u].to_numpy(float)
                g=v[h].to_numpy(float) if h else np.ones(len(y))
                val.append(np.r_[y.sum()/g.sum(),(W@y)/(W@g)])
            out[name]=val
            summary.append([m,name,*[a[0] for a in val],v.Y.sum()/v.post.sum(),v.failed.sum()/v.A.sum(),v.unsafe.sum(),v.F.mean()])
        for name in ['gap','matched']:
            row=[m,name]
            for ref,other in zip(out['individual'],out[name]):
                diff=ref-other
                row.extend([diff[0],*np.quantile(diff[1:],[.025,.975])])
            contrast.append(row)
    names='full last minOpen allOpen'.split()
    res=pd.DataFrame(summary,columns=['m','design',*names,'post','failure','unsafeRuns','meanF'])
    res.to_csv(OUT/'random_service.csv',index=False)
    ci=pd.DataFrame(contrast,columns=['m','other',*[v+s for v in names for s in ('','Lo','Hi')]])
    ci.to_csv(OUT/'random_pairs.csv',index=False)
    print(res.round(5).to_string(index=False))
    print(ci.iloc[:,:8].round(5).to_string(index=False))


if __name__=='__main__':
    info=pd.read_csv(OUT/'profile_cases.csv.gz')
    parts=[]
    for m,z in info.groupby('m'):
        systems=[(list(map(float,x.q.iloc[0].split())),{u.design:list(map(int,u.allocation.split())) for u in x.itertuples()}) for _,x in z.groupby('profile')]
        for a in range(0,1000,100):parts.append((int(m),a,systems[a:a+100]))
    with ProcessPoolExecutor(max_workers=5) as ex:
        rows=[r for x in ex.map(simulate,parts) for r in x]
    df=pd.DataFrame(rows,columns='m profile seed design F G post A Y failed unsafe Glast Ylast minOpen allOpen minP stillLast p quotas observations floors'.split())
    df.to_csv(OUT/'random_runs.csv.gz',index=False)
    summarize(df)
