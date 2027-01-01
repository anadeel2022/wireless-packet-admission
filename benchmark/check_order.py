"""Verify insertion order with absolute slot keys independently of the archived DP."""
import ast
import sys
from collections import defaultdict
from functools import lru_cache
import pandas as pd
from paths import BASE, OUT, ROOT
from dynamic import masks
sys.path.insert(0,str(BASE/'benchmark_code'))
from evidence_iot.packing import reserve
from run_final_evaluation import main_cases

def compute(c,K,start,horizon):
    rates=(c.arrival_probability,)*2
    D=tuple(c.deadline_for(i) for i in range(2))
    p=c.probabilities
    end=start+horizon
    @lru_cache(None)
    def packing(z,t):
        return reserve([(j,d,r) for j,i,d,r in z],t,1,{j:i for j,i,d,r in z})
    states={():1.}
    result=0.
    for t in range(start,end+max(D)-1):
        nxt=defaultdict(float)
        for z,pr in states.items():
            for msk,mass in (masks(rates) if t<end else [((),1.)]):
                active=z
                for i in sorted(msk,key=lambda j:(j-t)%2):
                    if K[i] is None:continue
                    alt=active+((t*2+i,i,t+D[i]-1,K[i]),)
                    if packing(alt,t) is not None:active=alt
                plan=packing(active,t)
                assert plan is not None
                picked=[i for i,(j,*_) in enumerate(active) if t in plan[j]]
                if not picked:nxt[active]+=pr*mass;continue
                assert len(picked)==1
                k=picked[0]
                j,i,d,r=active[k]
                assert d>=t
                success=active[:k]+active[k+1:]
                failure=active[:k]+((j,i,d,r-1),)+active[k+1:] if r>1 else success
                result+=pr*mass*p[i]
                nxt[success]+=pr*mass*p[i]
                nxt[failure]+=pr*mass*(1-p[i])
        states=nxt
    assert set(states)=={()} and abs(sum(states.values())-1)<1e-10
    return result

if __name__=='__main__':
    cases=dict(main_cases())
    terms=pd.read_csv(BASE/'original/block_bound_components.csv.gz')
    ref=pd.read_csv(BASE/'original/block_bound_summary.csv.gz').set_index('scenario')
    assert len(terms)==360
    blocks=[]
    for r in terms.itertuples():
        y=compute(cases[r.scenario],ast.literal_eval(r.gates),10+r.block_start,r.block_length)
        blocks.append(abs(y-r.empty_start_expected_deliveries))
    print('Absolute-time insertion-order simulation DP, maximum error across 360 unweighted block values',max(blocks))
    assert max(blocks)<1e-10
    for name,c in cases.items():
        rows=terms[(terms.scenario==name)&(terms.block_start==0)]
        assert abs(rows.gate_probability.sum()-1)<1e-10
        y=sum(q.gate_probability*compute(c,ast.literal_eval(q.gates),10,120) for q in rows.itertuples())
        print(name,y,'absolute error',abs(y-ref.loc[name,'exact_full_policy_expectation']))
        assert abs(y-ref.loc[name,'exact_full_policy_expectation'])<1.e-9
