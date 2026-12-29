from large import *
from dynamic import oracle_curve,edf_values,actions,edf_kernel
from itertools import product
# Exhaust every allocation satisfying the individual qualification requirements.
def solve(arg):
 m,T,e,rho=arg; p=tuple(np.linspace(.90,.83,m));d=3;D=(d,)*m;rate=(.70/m,)*m
 ns=np.arange(3,T+3);a=.05/m
 w=[]
 for x in p:
  cdf=[binom.sf(binom.isf(a,ns,1-e**(1/j)),ns,x) for j in range(1,d+1)]
  w.append(np.column_stack([1-cdf[-1],cdf[0],cdf[1]-cdf[0],cdf[2]-cdf[1]]))
 choices=[np.flatnonzero(y[:,0]<=1-rho+1e-12) for y in w]
 if any(len(c)==0 for c in choices) or sum(c[0] for c in choices)>=T:return []
 lim=T-1-sum(c[0] for c in choices)
 choices=[c[c<=lim+c[0]] for c in choices]
 # Process compact vectors of admissible count indices.
 P=np.array([[]],dtype=int)
 for c in choices:
  j,k=np.where(P.sum(1)[:,None]+c[None,:]<T)
  P=np.column_stack((P[j],c[k]))
 H=T-P.sum(1);M=np.zeros((2,len(H)))
 for K in product(*[np.flatnonzero(x[c].max(0)>0) for x,c in zip(w,choices)]):
  weights=np.ones(len(H))
  for a,i in enumerate(K):weights*=w[a][P[:,a],i]
  if not weights.any():continue
  M[0]+=weights*oracle_curve(K,D,p,rate,max(H))[H]
  M[1]+=weights*edf_values(K,D,p,rate,max(H))[H,0,0]
  for fn in (actions,edf_kernel,oracle_curve,edf_values):fn.cache_clear()
 assert np.min(M[0]-M[1])>-1e-7
 out=[]
 for kind,i in [('quota',0),('joint',M[0].argmax()),('bestEDF',M[1].argmax())]:
  out.append([m,T,e,rho,len(H),kind,' '.join(map(str,P[i]+3)),H[i],M[0,i],M[1,i]])
 print(out,flush=True)
 return out
if __name__=='__main__':
 args=[(2,512,.05,.9),(2,512,.01,.5),(3,256,.05,.9),(3,512,.05,.9),(4,256,.05,.9)]
 with Pool(5) as pool:r=pool.map(solve,args)
 pd.DataFrame(sum(r,[]),columns='m T eps rho pairs method n H optimal edf'.split()).to_csv('joint.csv',index=False)
