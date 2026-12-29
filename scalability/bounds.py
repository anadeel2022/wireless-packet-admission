from large import *
from model import law
from scipy.optimize import linprog
from scipy.stats import t
def bound(p,W,H,r,validate=False):
 m,d=len(p),W.shape[1]-1
 # Expected workload LP collapses to fractional knapsack
 lam=r/m
 cap=H+d-1;U=0.
 for i in np.argsort(-p):
  used=min(cap,H*lam*(1-W[i,0])*(1-(1-p[i])**d)/p[i])
  U+=used*p[i];cap-=used
 if validate:
  k=np.arange(1,d+1);P=1-(1-p[:,None])**k
  A=np.vstack([(P/p[:,None]).ravel(),np.kron(np.eye(m),np.tri(d))])
  b=np.r_[H+d-1,(H*lam*W[:,1:].cumsum(1)).ravel()]
  sol=linprog(-P.ravel(),A_ub=A,b_ub=b)
  assert sol.success and abs(U+sol.fun)<1e-6
 # For each k split into cheap and expensive. Expensive reservation count at most floor(d/k).
 # Jointly tighten by capping number of admitted packets in full batch via DP on sorted smallest floors
 from collections import defaultdict
 prob={():1.}
 for row in W:
  nxt=defaultdict(float)
  modes=[(0,1-lam*(1-row[0]))]+[(i,lam*row[i]) for i in range(1,d+1) if row[i]>0]
  for state,q in prob.items():
   for i,a in modes:
    z=trim(state,i,d)
    nxt[z]+=a*q
  prob=nxt
 assert abs(sum(prob.values())-1)<1e-10
 # maximum success of each admission <= best p at d, or tighter using sum of attempts<=d 
 rewards=[0]+[b*(1-(1-max(p))**(d//b))+(d%b)*max(p)*(1-max(p))**(d//b) for b in range(1,d+1)]
 batch=H*sum(rewards[len(z)]*q for z,q in prob.items())
 return U,min(U,batch)
@lru_cache(None)
def trim(state,i,d):
 if i==0:return state
 z=sorted(state+(i,))
 while sum(z)>d:z.pop()
 return tuple(z)
def largeblock(arg):
 m,d,den,het=arg
 x=pd.read_csv('large.csv').query('m==@m and d==@d and den==@den and heterogeneous==@het and H>0')
 info=np.load(f'out/gates_{m}_{d}_{den}_{het}.npz');p=info['p'];w=info['laws']
 rows=[]
 for key,X in x.groupby('case'):
  O=np.load('out/'+key+'.npz')['counts'];G=O[:,0,0]
  for a,j in enumerate(X.itertuples()):
   u,b=bound(p,w[a],j.H,j.load)
   Y=O[:,a,1];q=O[:,0,1]-Y;diff=q.sum()/G.sum()
   err=t.ppf(.975,R-1)*np.std(q-diff*G,ddof=1)/np.sqrt(R)/G.mean()
   rows.append([key,j.policy,u,b,1-Y.mean()/b,diff,diff-err,diff+err,Y.std(ddof=1)/np.sqrt(R)])
 return rows
if __name__=='__main__':
 jobs=[(m,d,den,h) for m in (8,16,32,64,128,256) for d in (3,5,7) for den in sorted({m,256}) for h in (0,1)]
 with Pool(5) as pool:rows=sum(pool.map(largeblock,jobs,chunksize=1),[])
 b=pd.DataFrame(rows,columns='case policy LP upper estimated_headroom quota_minus_policy low high se_packets'.split())
 x=pd.read_csv('large.csv').merge(b,how='left',on=['case','policy'])
 x.to_csv('scale_results.csv',index=False)
