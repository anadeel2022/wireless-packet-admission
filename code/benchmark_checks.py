"""Independent tests for the allocation and service comparisons plus native L-LDF traces."""
import json
import math
from itertools import product,combinations_with_replacement
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from fractions import Fraction as Fr
from model import OUT, feasible
from dispatch import choose, famix, trial
from allocation import apt


def primitives():
    counts = {}
    # APT against a direct recomputation from all selected observations. Rational threshold.
    count = 0
    for bits in product((0,1), repeat=10):
        tape = np.array(bits).reshape(5,2)
        for initial in (1,2):
            n,s,opened,path = apt(tape,6,initial,.625,0.,True)
            t = [initial]*2
            record = []
            for k in range(6-2*initial):
                loss = [Fr(int(sum(tape[:a,i])),a)-Fr(5,8) for i,a in enumerate(t)]
                index = [a*x*x for x,a in zip(loss,t)]
                j = index.index(min(index))
                t[j]+=1
                record.append(j)
            assert path==record and t==n and s==[sum(tape[:a,i]) for i,a in enumerate(n)]
            assert opened==[int(8*x>=5*a) for x,a in zip(s,n)]
            count+=1
    counts['aptHistories']=count
    # Direct support enumeration with rational arithmetic.
    count = 0
    for n in range(1,9):
        for v in combinations_with_replacement(range(1,7),n):
            weights = v[::-1]
            for k in range(n,0,-1):
                c=Fr(k-1,1)/sum(Fr(1,x) for x in weights[:k])
                if c<=weights[k-1]:
                    want=[float(1-c/x) for x in weights[:k]]+[0.]*(n-k)
                    break
            got=famix(weights)
            assert max(abs(x-y) for x,y in zip(want,got))<1e-12
            assert abs(sum(got)-1)<1e-12 and min(got)>=0
            count+=1
    counts['famixVectors']=count
    count=0
    for n in range(1,5):
        for z in combinations_with_replacement([(h-1,r) for h in range(1,6) for r in range(1,h+1)],n):
            jobs=[(h,i,r) for i,(h,r) in enumerate(z)]
            if not feasible(jobs):continue
            allowed = []
            for j in range(n):
                y=jobs.copy()
                h,i,r=y.pop(j)
                if r>1:y.append((h,i,r-1))
                if feasible(y,1):allowed.append(j)
            for u in [.01,.25,.5,.99]:
                for name in ['FAMIX','LLDF','EDF']:
                    j,size=choose(jobs,0,[.75]*n,list(range(1,n+1)),name,u,True)
                    assert j in allowed and size==len(allowed)
                    count+=1
    counts['dispatchDecisions']=count
    # Output-device trace differs between rules on an urgent packet and a heavy debt.
    assert choose([(0,1,1),(2,0,1)],0,[1.,1.],[2.,1.],'LLDF',.5,False)[0]==0
    assert choose([(0,1,1),(2,0,1)],0,[1.,1.],[2.,1.],'FAMIX',.5,False)[0]==1
    # Entire small-horizon simulator including expiries and failed protected jobs.
    totals=0
    for p in ['LLDF','FAMIX','EDF']:
        for g in [True,False]:
            for bits in product([False,True],repeat=8):
                ack=np.array(bits).reshape(4,2)
                value=trial(p,g,(.5,.5),(.5,.5),1.,(2,3),(2,3),.8,[[0,1],[1,0],[],[]],ack,[.4]*4,[2,2])
                assert value[0]==4 and value[2]<=4
                totals+=1
    counts['tinyPaths']=totals
    return counts


def native(part):
    # Sec. VII-C in Deng et al. (2017), using the displayed, rounded input targets.
    scene,seed,exact=part
    if scene=='offset':
        q0,q1=.2187,.2187
        offset=2
        d=4
    else:
        q0,q1=.2344,.1250
        offset=0
        d=3
    if exact:
        q0,q1=(7/32,7/32) if scene=='offset' else (15/64,1/8)
    debt=[0.,0.]
    p=(.5,.5)
    z=[]
    hits=[0,0]
    rows=[]
    horizon=1_000_000
    rng=np.random.default_rng(seed)
    for k in range(0,horizon,10000):
        for t,x in enumerate((rng.random((10000,2))<.5).tolist(),k):
            if t%4==0:z.append((t+3,0,0))
            if t%4==offset:
                z.append((t+d-1,1,0))
                z.sort()
            if z:
                j,_=choose(z,t,p,debt,'LLDF',0.,False)
                arm=z[j][1]
                if x[arm]:
                    hits[arm]+=1
                    z.pop(j)
                    debt[arm]=max(0.,debt[arm]-1.)
                while z and z[0][0]==t:z.pop(0)
            debt[0]+=q0
            debt[1]+=q1
        if k+10000 in (10000,100000,1000000):
            rows.append([scene,exact,seed,k+10000,*hits,q0,q1])
    return rows


def evaluate():
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows=[r for x in ex.map(native,[(name,42070000+100*b+j,exact) for exact in (False,True) for b,name in enumerate(['offset','aligned']) for j in range(32)]) for r in x]
    runs=pd.DataFrame(rows,columns='profile exact seed horizon y1 y2 target1 target2'.split())
    runs.to_csv(OUT/'lldf_check_runs.csv',index=False)
    rows=[]
    for (pr,exact,h),x in runs.groupby(['profile','exact','horizon']):
        w=np.random.default_rng(int(x.seed.min())+300).multinomial(len(x),[1/len(x)]*len(x),size=2000)
        for i in (1,2):
            rates=x['y'+str(i)].values/h
            target=x['target'+str(i)].iloc[0]
            bounds=np.quantile(w@rates/len(x),[.025,.975])
            rows.append([pr,exact,h,i,target,rates.mean(),*bounds,rates.mean()-target])
    summary=pd.DataFrame(rows,columns='profile exact horizon link target estimate lo hi residual'.split())
    summary.to_csv(OUT/'lldf_check.csv',index=False)
    print(summary.round(6).to_string(index=False))


if __name__=='__main__':
    tests=primitives()
    print(tests,flush=True)
    (OUT/'benchmark_checks.json').write_text(json.dumps(tests,indent=2)+'\n')
    evaluate()
