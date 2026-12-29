from large import *
from dynamic import actions,edf_kernel,oracle_curve,edf_values
from model import law
from itertools import product
def exact(arg):
 m,d,e=arg
 p=tuple(np.linspace(.9,.83,m));D=(d,)*m
 n=np.arange(3,513);k=binom.isf(.05/m,n,1-e**(1/d))+1
 counts=[next(iter(n[binom.sf(k-1,n,x)>=.90]),None) for x in p]
 if None in counts or sum(counts)-3*m>=512:return
 F=sum(counts)-3*m
 if d==5 and m>3:return
 rows=[];start=time.process_time()
 w=np.array([law(a,.05/m,'CP',x,e,d) for a,x in zip(counts,p)])
 for load in [.35,.70,1.4]:
  rate=(load/m,)*m
  opt=np.zeros(513-F);edf=opt.copy();N=A=B=0;tic=time.process_time()
  for K in product(*[np.flatnonzero(y) for y in w]):
   K=tuple(map(int,K));mass=np.prod([y[i] for y,i in zip(w,K)])
   states,moves,_,_,_=actions(K,D,rate);N+=len(states);A+=moves.shape[1];B+=1
   o=oracle_curve(K,D,p,rate,512-F);v=edf_values(K,D,p,rate,512-F)[:,0,0]
   assert np.min(o-v)>-1.e-8
   opt+=mass*o;edf+=mass*v
   for fn in (actions,edf_kernel,oracle_curve,edf_values):fn.cache_clear()
  for T in [64,128,256,512]:
   if T>F:rows.append(dict(m=m,d=d,eps=e,load=load,T=T,H=T-F,counts=' '.join(map(str,counts)),optimal=opt[T-F],edf=edf[T-F],gap=1-edf[T-F]/opt[T-F],states=N,actions=A,floors=B,cpu=time.process_time()-tic,rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
  print(arg,load,N,A,time.process_time()-start,flush=True)
  pd.DataFrame(rows).to_csv(f'out/exact_{m}_{d}_{e}.csv',index=False)
if __name__=='__main__':
 grid=[]
 for m,d,e in product(range(2,7),[2,3,5],[.05,.01]):
  n=np.arange(3,513);k=binom.isf(.05/m,n,1-e**(1/d))+1
  counts=[next(iter(n[binom.sf(k-1,n,x)>=.9]),None) for x in np.linspace(.9,.83,m)]
  for T in [64,128,256,512]:
   ok=None not in counts and sum(counts)-3*m<T
   grid.append([m,d,e,T,ok,ok and (d<5 or m<=3)])
 pd.DataFrame(grid,columns=['m','d','eps','T','feasible','enumerated']).to_csv('grid.csv',index=False)
 with Pool(6,maxtasksperchild=1) as pool:pool.map(exact,[(m,3,.05) for m in range(6,1,-1)]+list(product([2,3],[5],[.01,.05])),chunksize=1)
