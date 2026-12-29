import numpy as np, pandas as pd,ctypes as ct, time,resource,sys
from scipy.stats import binom
from functools import lru_cache
from multiprocessing import Pool
sys.path.insert(0,'../code')
from model import table
from pathlib import Path
run=ct.CDLL('./sim.so').run
run.argtypes=[ct.c_int]*4+[ct.c_double]+[ct.c_int]*2+[ct.c_uint64]+[ct.c_void_p]*5
run.restype=None
R=1000
@lru_cache(None)
def quotas(m,d,den):
 n=np.arange(3,601); th=1-.05**(1/d);a=.05/den
 k=binom.isf(a,n,th).astype(int)+1
 assert (binom.sf(k-1,n,th)<=a).all() and (binom.sf(k-2,n,th)>a).all()
 return {p:n[np.flatnonzero(binom.sf(k-1,n,p)>=.9)[0]] for p in [.95,.92,.90,.88,.86,.84,.82,.80]}
def designs(m,d,den,het):
 p=np.tile([.95,.92,.90,.88,.86,.84,.82,.80],m//8) if het else np.full(m,.9)
 n=np.array([quotas(m,d,den)[x] for x in p])
 w=(p-1+.05**(1/d))**-2;raw=n.sum()*w/w.sum()
 gap=np.floor(raw).astype(int);gap[np.argsort(gap-raw,kind='stable')[:n.sum()-gap.sum()]]+=1
 b,e=divmod(n.sum(),m);bal=np.full(m,b);bal[np.argsort(p,kind='stable')[:e]]+=1
 plans=dict(quota=n,gap=gap,balanced=bal)
 assert min(gap)>=3 and gap.sum()==n.sum()==bal.sum()
 return p,plans
def task(arg):
 m,d,den,het=arg
 p,plans=designs(*arg);F=sum(plans['quota'])-3*m
 seed=20261229+m*10000+d*100+het
 rng=np.random.default_rng(seed)
 gates=np.zeros((R,3,m),np.int32);op=np.zeros((3,m));laws=np.zeros((3,m,d+1))
 for i in range(m):
  prefix=np.cumsum(rng.random((R,max(v[i] for v in plans.values())))<p[i],axis=1)
  for a,ns in enumerate(plans.values()):
   n=ns[i];L,K,w=table(n,.05/den,'CP',p[i],.05,d)
   gates[:,a,i]=K[prefix[:,n-1]];laws[a,i]=np.bincount(K,weights=w,minlength=d+1);op[a,i]=1-laws[a,i,0]
 assert op[0].min()>=.9-1e-10
 rows=[];dev=[]
 for Ttype,T in [('scaled',150*m),('fixed',2400)]:
  H=T-F
  for r in [.35,.7,1.4]:
   name=f'{m}_{d}_{den}_{het}_{Ttype}_{r}'
   out=np.zeros((R,3,8),np.int32);G=np.zeros(m,np.int32);Y=np.zeros((3,m),np.int32)
   if H>0:
    tic=time.process_time()
    run(m,d,F,H,r,3,R,seed+int(r*100)*1000000000,*[x.ctypes.data for x in (p,gates,out,G,Y)])
    cpu=time.process_time()-tic
    assert np.all(out[:,:,1].sum(0)==Y.sum(1)) and G.sum()==out[:,0,0].sum()
    np.savez_compressed('out/'+name+'.npz',counts=out)
   for a,(policy,n) in enumerate(plans.items()):
    z=dict(case=name,m=m,d=d,den=den,heterogeneous=het,horizon=Ttype,T=T,F=F,H=H,load=r,policy=policy,seed=seed,qual_min=min(op[a]),qual_mean=op[a].mean(),empirical_min=(gates[:,a]>0).mean(0).min())
    if H>0:
     g,y,ad,fail,att,bad,early,miss=out[:,a].sum(0)
     z.update(cpu_per_batch=cpu,peak_worker_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,delivered=y/R,offered=g/R,full=y/g,post=y/(H*r*R),minimum=(Y[a]/G).min(),weak=Y[a,p==min(p)].sum()/G[p==min(p)].sum(),admitted=ad,failed=fail,unsafe=bad,early=early,shortfall=miss,attempts=att)
     for i in range(m):dev.append([name,policy,i,p[i],n[i],op[a,i],G[i],Y[a,i]])
    rows.append(z)
 np.savez_compressed(f'out/gates_{m}_{d}_{den}_{het}.npz',K=gates,p=p,laws=laws)
 print(arg,F,flush=True)
 return rows,dev
if __name__=='__main__':
 jobs=[(m,d,den,h) for m in (8,16,32,64,128,256) for d in (3,5,7) for den in sorted({m,256}) for h in (0,1)]
 with Pool(6) as pool: res=pool.map(task,jobs,chunksize=1)
 pd.DataFrame(sum([a for a,b in res],[])).to_csv('large.csv',index=False)
 pd.DataFrame(sum([b for a,b in res],[]),columns='case policy i p probes qualification generated delivered'.split()).to_csv('devices.csv',index=False)
