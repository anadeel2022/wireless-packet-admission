"""Synthetic straight pass. Run python mobility/passby.py from the audit root."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'code'))
from model import table,execute,select,feasible,floor_at
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from scipy.stats import t as student
from functools import lru_cache
plans={'Entry':(32,0,0),'Front':(96,0,0),'Refresh':(32,32,32),'Hold':(32,32,0),'Frozen':(32,32,32),'Known':(0,0,0)}
@lru_cache(None)
def keys(n,a):
 return table(n,a,'CP',.9,.05,3)[1].tolist()
def block(args):
 L,case,start=args
 ps=[(.75,.70),(.96,.91),(.75,.70)]
 if case=='flat': ps=[(.82,.77)]*3
 if case=='mild': ps=[(.80,.75),(.86,.81),(.80,.75)]
 M=L//3
 rows=[]
 for seed in range(start,start+50):
  rng=np.random.default_rng([41719,L,seed])
  arr=rng.random((L,2))<.35
  U=rng.random((L,2))
  offers=int(arr.sum())
  jobs=[[] for _ in range(L)]
  for t,i in zip(*(x.tolist() for x in np.nonzero(arr))): jobs[t].append(i)
  for t in range(1,L,2):jobs[t].reverse()
  for name,plan in plans.items():
   if 2*max(plan)>M: continue
   A=bad=failed=lost=used=cl=capacity=available=0
   by=[]
   for h,(n,p) in enumerate(zip(plan,ps)):
    b=h*M; end=b+M; first=min(b+2*n,end)
    lost+=int(arr[b:first].sum())
    prev=A-failed
    if name=='Known': K=[floor_at(x,.05,3) for x in p]
    elif n and (name!='Frozen' or h==0):
     K=[0,0]
     if first-b==2*n:
      key=keys(n,.05/(2*sum(k>0 for k in plan)))
      K=[key[int((U[b+i:first:2,i]<p[i]).sum())] for i in range(2)]
    unsafe=[int(k>0 and (1-x)**k>.05+1e-12) for k,x in zip(K,p)]
    z=[]
    available+=(end-first)*int(any(K))
    for t in range(first,end):
     if jobs[t]:
      d=min(3,end-t)
      z,accepted=select(z,jobs[t],K,[d,d],t)
      closed=sum(not K[i] for i in jobs[t])
      cl+=closed;capacity+=len(jobs[t])-len(accepted)-closed
      A+=len(accepted)
      for i in accepted: bad+=unsafe[i]
     if z:
      due,i,r=z[0]; assert t<=due<end
      ack=U[t,i]<p[i];used+=1
      failed+=int(not ack and r==1)
      execute(z,ack)
      assert feasible(z,t+1)
    assert not z
    by.append(A-failed-prev)
   probes=sum(min(M,2*n) for n in plan)
   assert offers==lost+cl+capacity+A and used+probes<=L and sum(by)==A-failed
   rows.append([case,L,seed,name,offers,probes,L-probes,available,used,lost,cl,capacity,A,failed,bad,A-failed,*by])
 return rows
if __name__=='__main__':
 with ProcessPoolExecutor(7) as pool:
  r=list(pool.map(block,[(L,c,s) for c in ['pass','flat','mild'] for L in [240,480,960,1920] for s in range(0,1000,50)]))
 df=pd.DataFrame(sum(r,[]),columns='case slots seed policy offered probes service openSlots attempts trainingLoss closed capacity admitted failed unsafe delivered inbound center outbound'.split())
 df.to_csv(root/'contacts.csv.gz',index=False)
 df['timely']=100*df.delivered/df.offered
 g=df.groupby(['case','slots','policy'])
 out=g.mean().drop(columns='seed')
 for k in ['unsafe','failed']:out[k+'Pct']=100*out[k]/out.admitted.replace(0,np.nan)
 out.to_csv(root/'means.csv')
 rows=[]
 for (c,L),x in df.groupby(['case','slots']):
  a=x.pivot(index='seed',columns='policy',values='timely')
  for ref in plans:
   if ref=='Refresh' or ref not in a:continue
   y=a.Refresh-a[ref]; h=student.ppf(.975,len(y)-1)*y.sem()
   rows.append([c,L,ref,len(y),y.mean(),y.mean()-h,y.mean()+h])
 pd.DataFrame(rows,columns='case slots comparator pairs diff lower upper'.split()).to_csv(root/'paired.csv',index=False)
