"""Evaluate the fixed inverse-squared-gap principle with the same downstream optimum.
Search integer budgets exactly. Restrict to feasible splits after quota rounding.
"""
from model import OUT
from design import opt_design
import numpy as np
import pandas as pd


def run():
    out=[]
    comparison=[]
    q=(.90,.83)
    for eps,access in [(.05,.9),(.01,.5)]:
        grid=opt_design(q,eps,(.35,.35))
        grid['cost']=grid.n1+grid.n2
        weights=(np.array(q)-(1-eps**(1/3)))**-2
        grid['split']=np.maximum(3,np.minimum(grid.cost-3,np.floor(grid.cost*weights[0]/weights.sum()+.5))).astype(int)
        # Use the direct opening law for the feasible masks. Exclude negative round-off at probability 0.
        grid['minOpen']=grid[['u1','u2']].min(axis=1).clip(0,1)
        cases={'free':grid,'gap':grid[grid.n1==grid.split],'equal':grid[grid.n1==grid.n2]}
        assert len(cases['gap'])==512
        for mode,g in cases.items():
            for rho in [0.,access]:
                selected=g[g.minOpen>=rho]
                if not len(selected):
                    out.append([eps,rho,mode,0,*([None]*8)])
                    continue
                opt=selected.loc[selected.optimal.idxmax()]
                out.append([eps,rho,mode,len(selected),opt.n1,opt.n2,opt.H,opt.u1,opt.u2,opt.minOpen,opt.optimal,opt.edf])
        for cost in ([84,104] if eps==.05 else [126,162,360]):
            for mode,g in cases.items():
                selected=g[g.cost==cost]
                row=selected.loc[selected.optimal.idxmax()]
                comparison.append([eps,cost,mode,row.n1,row.n2,row.H,row.u1,row.u2,row.minOpen,row.optimal,row.edf])
    df=pd.DataFrame(out,columns='eps rho method feasible n1 n2 H a1 a2 minOpen optimal EDF'.split())
    df.to_csv(OUT/'quotas.csv',index=False)
    c=pd.DataFrame(comparison,columns='eps cost method n1 n2 H a1 a2 minOpen optimal EDF'.split())
    c.to_csv(OUT/'quotas_fixed.csv',index=False)
    print(df.round(5).to_string(index=False))
    print(c.round(5).to_string(index=False))


if __name__=='__main__':
    run()
