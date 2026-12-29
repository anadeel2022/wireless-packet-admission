"""Mean-preserving serial dependence in service following independent calibration.
Each device's stationary two-state success indicator is hidden until selected.
"""
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import numpy as np
import pandas as pd
from model import OUT,table,select,execute,feasible
from numerics import tail, threshold
from decimal import localcontext


def floors(d,c):
    # Calibrations are i.i.d. A lower bound on every subsequent conditional success
    # is (1-c) * L. Verify threshold crossings using a second arithmetic path.
    L = table(64,.025,'CP',.90,.05,d)[0]
    out = np.zeros(65,int)
    with localcontext() as ctx:
        ctx.prec=65
        for k in range(d,0,-1):
            t = threshold(Decimal('.05'),k)/(1-Decimal(str(c)))
            if t>=1:
                assert not np.any(((1-(1-c)*L)**k)<=.05)
                continue
            passing=np.flatnonzero(((1-(1-c)*L)**k)<=.05)
            j = int(min(passing,default=65))
            assert tail(64,j,t)<=Decimal('.025')<tail(64,j-1,t)
            out[j:]=k
    return out


def run(part):
    c,first = part
    p = (.90,.83)
    T = 512
    H = T-122
    lookups = {(d,z): floors(d,z) for d in (3,5) for z in (0.,c)}
    rows=[]
    for seed in range(first,first+250):
        rng=np.random.default_rng(seed)
        counts=(rng.random((64,2))<p).sum(axis=0)
        X=rng.random((T,2))<.35
        offered=int(X.sum())
        a=[[] for t in range(H+4)]
        for t,i in zip(*[x.tolist() for x in np.nonzero(X[122:])]):
            a[t].append(i)
        for t in range(1,H,2):a[t].reverse()
        fresh=rng.random((H+4,2))<p
        keep=rng.random((H+4,2))<c
        keep[0,:]=False
        # Fresh on reset, retain the previous hidden bit with probability c.
        idx=np.maximum.accumulate(np.where(keep,0,np.arange(H+4)[:,None]),axis=0)
        Y=fresh[idx,np.arange(2)]
        ack=Y.tolist()
        for d in (3,5):
            for mode in ('unadjusted','conditional'):
                z=0. if mode=='unadjusted' else c
                K=lookups[d,z][counts].tolist()
                D=(d,d)
                jobs=[]
                accepted=delivered=failed=attempts=flagged=0
                for t in range(H+d-1):
                    jobs,admit=select(jobs,a[t],K,D,t)
                    accepted+=len(admit)
                    for i in admit:
                        flagged+=int((1-(1-c)*p[i])**K[i]>.05+1e-13)
                    if jobs:
                        _,i,r=jobs[0]
                        hit=ack[t][i]
                        delivered+=int(hit)
                        failed+=int(not hit and r==1)
                        attempts+=1
                        execute(jobs,hit)
                        assert feasible(jobs,t+1)
                assert not jobs and delivered+failed==accepted
                rows.append((seed,c,d,mode,*counts,*K,offered,accepted,delivered,failed,attempts,
                             flagged,int(flagged>0),int(not any(K)),int(Y[:,0].sum()),int(Y[:,1].sum())))
    return rows


def summarize(df):
    rows=[]
    W=np.random.default_rng(38150010).multinomial(1000,[.001]*1000,size=2000).astype(float)
    for (d,c),x in df.groupby(['deadline','retention']):
        ref = x.query("policy=='unadjusted'").sort_values('seed')
        g = ref.generated.to_numpy(dtype=float)
        for key,y in x.groupby('policy'):
            y=y.sort_values('seed')
            assert (y.seed.values==ref.seed.values).all() and (y.generated.values==g).all()
            if c==0:assert np.array_equal(ref.drop(columns='policy').values,y.drop(columns='policy').values)
            def stats(num,den):
                if not sum(den):return [None]*3
                bn=W@num
                bd=W@den
                ok=bd>0
                return [sum(num)/sum(den), *np.quantile(bn[ok]/bd[ok],[.025,.975])]
            a=y.admitted.to_numpy(dtype=float)
            b=y.delivered.to_numpy(dtype=float)
            e=y.failed.to_numpy(dtype=float)
            rows.append([d,c,key,*stats(b,g),*stats(e,a),*stats(b-ref.delivered.values,g),int(a.sum()),
                       int(e.sum()),y['empty'].sum(),y.boundRuns.sum(),y.good1.mean()/394,y.good2.mean()/394])
    r=pd.DataFrame(rows,columns='deadline retention policy service lo hi failure failLo failHi contrast low high admitted failed allClosed boundRuns mean1 mean2'.split())
    r.to_csv(OUT/'persistence.csv',index=False)
    print(r[['deadline','retention','policy','service','failure','admitted','allClosed','boundRuns']].round(5).to_string(index=False))


if __name__=='__main__':
    jobs=[(c,38100000+250*j) for c in (0.,.1,.2,.3,.4,.5,.6) for j in range(4)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[r for x in pool.map(run,jobs) for r in x]
    data=pd.DataFrame(rows,columns='seed retention deadline policy s1 s2 k1 k2 generated admitted delivered failed attempts flagged boundRuns empty good1 good2'.split())
    data.to_csv(OUT/'persistence_runs.csv.gz',index=False)
    summarize(data)
