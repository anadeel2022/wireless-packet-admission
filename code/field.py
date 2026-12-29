"""Time-ordered link diagnostic. Use the authors' data from a pinned snapshot.
Raw measurements remain with their providers. No MAC counterfactuals."""
from pathlib import Path
import numpy as np
import pandas as pd
from model import table,OUT
from urllib.request import urlopen
from itertools import islice
import csv
from scipy.optimize import linprog
from design import opt_design

nodes='5653 55ad 55e4 5599 55dd 5565 560b 5632 55b3 5563 630a'.split()
ref='66c350d88d28fa39516fbc90722bdd3d9930d991'
def read(node):
    url=f'https://raw.githubusercontent.com/wine-uoc/wisun_traces/{ref}/data_{node}.csv'
    with urlopen(url,timeout=180) as f:
        data=csv.DictReader(line.decode() for line in islice(f,35000))
        return pd.DataFrame([(a['day'],int(a['pkt_number']),int(a['pkt_retry']),
            sum(2**i for i,m in enumerate(['fsk','oqpsk','ofdm']) if a[m+'_rssi'])) for a in data])
def run():
    rows=[]
    inputs=[]
    for node in nodes:
        x=read(node)
        assert x.iloc[-1,0]>='2019-08-07'
        x=x[x[0]<'2019-08-07']
        assert x[1].is_monotonic_increasing and not x.duplicated([1,2]).any()
        assert x[1].max()-x[1].min()+1==9940
        for fill in (0,7):
            a=x.pivot(index=1,columns=2,values=3).reindex(range(x[1].min(),x[1].min()+9728))
            for j,m in enumerate(['FSK','OQPSK','OFDM']):
                b=(a.fillna(fill).values.astype(int)>>j)&1
                for block,window in enumerate(b.reshape(-1,256,3)):
                    s=window[:128].cumsum(1).clip(0,1).sum(0)
                    test=window[128:].cumsum(1).clip(0,1)
                    inputs.append([node,m,fill,block,*s,*window[86:128].cumsum(1).clip(0,1).sum(0),*test.sum(0)])
                    for method in ['CP','MLE','prefix','prefix42','three']:
                        if method=='prefix42':
                            t=window[86:128].cumsum(1).clip(0,1).sum(0)
                            k=next((u+1 for u,v in enumerate(t) if table(42,.025,'CP',.9,.05,1)[1][v]),0)
                        elif method=='prefix':
                            k=next((u+1 for u,v in enumerate(s) if table(128,.025, 'CP',.9,.05,1)[1][v]),0)
                        elif method=='three':k=3
                        else:k=table(128,.025,method,.9,.05,3)[1][s[0]]
                        y=int(test[:,k-1].sum()) if k else 0
                        rows.append([node,m,fill,block,method,*s,k,128,128*int(k>0),y,
                               128*int(k>0)-y,128*k,128-test[:,0].sum(),128-test[:,1].sum(),128-test[:,2].sum()])
    pd.DataFrame(inputs,columns='node mod fill block train1 train2 train3 last1 last2 last3 test1 test2 test3'.split()).to_csv(OUT/'field_inputs.csv',index=False)
    df=pd.DataFrame(rows,columns='node mod fill block method train1 train2 train3 k offered eligible delivered exhausted reserved fail1 fail2 fail3'.split())
    df.to_csv(OUT/'field_blocks.csv',index=False)
    z=df.groupby(['fill','method','mod']).sum(numeric_only=True)
    z['delivery']=z.delivered/z.offered
    z['loss']=z.exhausted/z.eligible
    z['commitment']=z.reserved/z.eligible
    z.to_csv(OUT/'field_summary.csv')
    print(z[['delivery','loss','commitment']].round(5))
    for (f,m),u in df.groupby(['fill','method']):
        print(f,m,len(u),u.offered.sum(),u.eligible.sum(),u.delivered.sum(),u.exhausted.sum(),u.delivered.sum()/u.offered.sum(),u.exhausted.sum()/u.eligible.sum(),u.reserved.sum()/u.eligible.sum())
def mix():
    out=[]
    for e,r in [(.01,.5),(.05,.9)]:
        d=opt_design((.90,.83),e,(.35,.35))
        mat=d[['u1','u2']].values.T.clip(0,1)
        res=linprog(-d.optimal.values,A_ub=-mat,b_ub=[-r,-r],A_eq=np.ones((1,len(d))),b_eq=[1.],method='highs')
        assert res.success and min(mat@res.x)>=r-1e-8
        price=-res.ineqlin.marginals
        bound=max(d.optimal.values+price@mat)-sum(price)*r
        assert abs(bound+res.fun)<1e-7
        for i in np.flatnonzero(res.x>1e-9):
            out.append([e,r,res.x[i],*d.iloc[i][['n1','n2','u1','u2','optimal']],-res.fun,*price,bound])
    z=pd.DataFrame(out,columns='eps rho weight n1 n2 open1 open2 value mixture dual1 dual2 upper'.split())
    z.to_csv(OUT/'quota_mixture.csv',index=False)
    print(z.to_string(index=False))
if __name__=='__main__':
    run()
    mix()
