from large import *
# Recover per-seed totals for the weakest class by replaying the exact same tape.
m,d,rate,F,H=256,3,.70,21920,16480
a=np.load('out/gates_256_3_256_1.npz');K=a['K'];p=a['p'];seed=22821530+70000000000
sums=np.load('out/256_3_256_1_scaled_0.7.npz')['counts']
rows=[]
for s in range(1000):
 G=np.zeros(m,np.int32);Y=np.zeros((3,m),np.int32);z=np.zeros((1,3,8),np.int32)
 # use dedicated version to set index for both RNG streams
 run1=ct.CDLL('./detail.so').run;run1.argtypes=run.argtypes+[ct.c_int];run1.restype=None
 run1(m,d,F,H,rate,3,1,seed,*[v.ctypes.data for v in [p,K[s],z,G,Y]],s)
 assert (z[0]==sums[s]).all()
 rows.append([G[p==.8].sum(),*Y[:,p==.8].sum(1)])
x=np.array(rows);np.savetxt('weak.csv',x,delimiter=',',fmt='%d',header='G,quota,gap,balanced',comments='')
rng=np.random.default_rng(322)
I=rng.integers(1000,size=(2000,1000))
for arr in [x,np.column_stack([sums[:,0,0],sums[:,:,1]])]:
 v=arr[I].sum(1)
 for i in [2,3]:
  print(np.percentile(100*(v[:,1]-v[:,i])/v[:,0],[2.5,97.5]))
