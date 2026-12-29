import sys
sys.path.insert(0,'../code')
from experiment import designs
from model import table,execute,feasible,select
import numpy as np,pandas as pd
from multiprocessing import Pool
def check(g):
 saved=pd.read_csv('../data/runs/'+g.name+'.csv.gz').query("method=='CP'").set_index('seed')
 H=g.T-g.F;m=2;D=[g.d]*m
 tally=np.zeros(6,int)
 for seed,row in saved.iterrows():
  rng=np.random.default_rng(seed)
  S=(rng.random((g.n,m))<g.p).sum(0);K=[int(table(g.n,g.alpha,'CP',p,g.eps,g.d)[1][s]) for p,s in zip(g.p,S)]
  train=rng.binomial(g.F*m,g.rate);arr=rng.random((H,m))<g.rate;U=rng.random((H+g.d-1,m))
  z=[];ledger={};ad=fail=hit=attempts=early=bad=0
  for t in range(len(U)):
   if t<H and (arr[t,0] or arr[t,1]):
    order=[i for i in (t%2,1-t%2) if arr[t,i]]
    z,accepted=select(z,order,K,D,t)
    for i in accepted:ledger[t+g.d-1,i]=[K[i],0];ad+=1
   if z:
    due,i,r=z[0];entry=ledger[due,i];entry[1]+=1;attempts+=1
    ack=U[t,i]<g.p[i];execute(z,ack)
    if ack or r==1:
     hit+=int(ack);fail+=int(not ack);early+=int(ack and entry[1]<entry[0])
     bad+=int(t>due or entry[1]>entry[0] or (not ack and entry[1]!=entry[0]))
     del ledger[due,i]
    assert feasible(z,t+1)
  assert not ledger and not z and [ad,hit,fail,attempts,early,train+arr.sum()]==[row.admitted,row.delivered,row.failed,row.attempts,row.earlyACK,row.offered]
  tally+=[ad,hit,fail,attempts,early,bad]
 return [g.name,len(saved),*tally]
if __name__=='__main__':
 with Pool(4) as pool:r=pool.map(check,designs()[1:9])
 pd.DataFrame(r,columns='scenario seeds admitted delivered failed attempts early violations'.split()).to_csv('audit.csv',index=False)
