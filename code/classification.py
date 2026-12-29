"""Direct classification check using Algorithm 1 in Locatelli et al. (ICML 2016).
The native endpoint and the evidence-backed retry decision have different losses.
"""
from allocation import apt,THRESHOLD
import numpy as np
import pandas as pd
from model import OUT
from concurrent.futures import ProcessPoolExecutor


def block(b):
    rows=[]
    p=(.95,.90,.82,.70,.65,.62,.58,.50)
    for seed in range(50200000+250*b,50200250+250*b):
        rng=np.random.default_rng(seed)
        tape=(rng.random((840,8))<p)
        streams=tape.tolist()
        for budget in (438,840):
            for rule in ('balanced','native','startup3'):
                if rule=='balanced':
                    n=[budget//8]*8
                    for j in range(budget%8):
                        n[7-j]+=1
                    s=[int(tape[:a,i].sum()) for i,a in enumerate(n)]
                    decisions=[int(y/a>=THRESHOLD) for y,a in zip(s,n)]
                else:
                    n,s,decisions,_=apt(streams,budget,1 if rule=='native' else 3)
                assert sum(n)==budget
                fp=sum(int(y and v<THRESHOLD) for y,v in zip(decisions,p))
                fn=sum(int(not y and v>=THRESHOLD) for y,v in zip(decisions,p))
                assert fp+fn<=8
                rows.append((seed,budget,rule,int(fp+fn==0),fp,fn,*n,*s))
    return rows


if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows=[v for part in ex.map(block,range(8)) for v in part]
    frame=pd.DataFrame(rows,columns='seed budget rule correct fp fn'.split()+[k+str(i+1) for k in ('n','s') for i in range(8)])
    frame.to_csv(OUT/'classification_runs.csv.gz',index=False)
    w=np.random.default_rng(50300000).multinomial(2000,np.full(2000,1/2000),size=2000).astype(float)
    out=[]
    for budget,x in frame.groupby('budget'):
        base=x.query("rule=='balanced'").sort_values('seed').correct.values
        for rule,y in x.groupby('rule'):
            y=y.sort_values('seed')
            delta=y.correct.values-base
            out.append([budget,rule,y.correct.mean(),y.fp.mean(),y.fn.mean(),delta.mean(),
                        *np.quantile(w@delta/2000,[.025,.975])])
    result=pd.DataFrame(out,columns='budget rule correct fp fn gap lo hi'.split())
    result.to_csv(OUT/'classification.csv',index=False)
    print(result.round(6).to_string(index=False))
