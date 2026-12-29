from bounds import *
from model import select,feasible,execute
def validate():
 # independently reproduce a batch from the C++ event generator using original Python EDF
 mask=2**64-1
 def rng(x):
  while True:
   x=(x+0x9e3779b97f4a7c15)&mask
   z=x;z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask
   yield z^(z>>31)
 def u(g):return ((next(g)>>11)+.5)*2**-53
 for m in [8,64,256]:
  for d in [3,5,7]:
   dat=np.load(f'out/gates_{m}_{d}_{m}_1.npz');p=dat['p'];K=dat['K']
   H=180;F=21;rate=1.4;seed=61423;N=24
   res=np.zeros((N,3,8),np.int32);G=np.zeros(m,np.int32);Y=np.zeros((3,m),np.int32)
   run(m,d,F,H,rate,3,N,seed,*[v.ctypes.data for v in [p,K,res,G,Y]])
   r=rate/m;emp=(1-r)**m;cdf=binom.cdf(np.arange(m+1),m,r);cdf=(cdf-emp)/(1-emp)
   for s in range(N):
    g=rng(seed+s*0x6a09e667f3bcc909);t=-1;arr=[[] for _ in range(H+d-1)];off=0
    while True:
     t+=1+int(np.log(u(g))/np.log(emp))
     if t>=F+H:break
     b=cdf.searchsorted(u(g));ids=set()
     while len(ids)<b:ids.add(next(g)%m)
     off+=b
     if t>=F:arr[t-F]=sorted(ids,key=lambda i:(i-t+F)%m)
    for a in range(3):
     z=[];ad=hit=fail=attempt=bad=early=0
     for t,order in enumerate(arr):
      z,accepted=select(z,order,K[s,a],[d]*m,t)
      ad+=len(accepted);bad+=sum((1-p[i])**K[s,a,i]>.05+1e-13 for i in accepted)
      if z:
       due,i,k=z[0];salt=next(rng(seed^(((s+1)<<32)|(t+F))))
       ack=u(rng(salt+i*0xd1342543de82ef95))<p[i];attempt+=1
       hit+=ack;fail+=not ack and k==1;early+=ack and k>1;execute(z,ack)
     assert np.array_equal(res[s,a],[off,hit,ad,fail,attempt,bad,early,0])
 print('648 Python/C++ comparisons passed')
def check(x):
 rows=[]
 for j in x.itertuples():
  p=np.linspace(.9,.83,j.m)
  W=np.array([law(int(n),.05/j.m,'CP',q,j.eps,j.d) for n,q in zip(j.counts.split(),p)])
  U,B=bound(p,W,j.H,j.load,True)
  assert j.edf<=j.optimal+1e-7 and j.optimal<=B+1e-7 and B<=U+1e-7
  rows.append([U,B,1-j.edf/B])
 x[['LP','upper','headroom']]=rows
 return x
if __name__=='__main__':
 validate()
 x=pd.concat([pd.read_csv(f) for f in sorted(Path('out').glob('exact*.csv'))],ignore_index=True)
 x=check(x);print(len(x),x.gap.min(),x.gap.max());print(x.groupby(['d','eps','load']).gap.agg(['min','max']))
 x.to_csv('exact_results.csv',index=False)
 if Path('joint.csv').exists():
  y=pd.read_csv('joint.csv').rename(columns={'n':'counts'});y['load']=.70;y['d']=3
  check(y).to_csv('joint_checked.csv',index=False)
