"""Independent checks of the short-contact benchmark and small illustrative examples."""
from pathlib import Path
import csv, json, sys
from math import log
import numpy as np
import pandas as pd
from scipy.stats import binom
from paths import BASE, OUT, ROOT
from model import lower, table
from dynamic import edf_mean,bracket
from old_flow import expectation, mixture
from run_final_evaluation import main_cases, _freeze_config, simulate_lldf, Profile, RACExactPolicy
from evidence_iot.environment import uniform
from evidence_iot.simulation import simulate
from scipy.optimize import brentq
def kl(p,q):
    return p*log(p/q)+(1-p)*log((1-p)/(1-q))
def cap(n,p,eps,alpha=.025):
    C=n*kl(p,1-eps**(1/3))
    return 1. if C>=log(1/alpha) else brentq(lambda x:kl(x,alpha)-C,alpha,1-1e-14)
print('Information upper bounds',cap(8,.83,.30),cap(64,.83,.01))
for method in ['CP','CS']:
    l,K,w=table(8,.025,method,.83,.30,3)
    print(method,l[6],K,w[K>0].sum())
    assert np.array_equal(K>0,np.arange(9)>=(6 if method=='CP' else 7))
    ed=edf_mean(8,(.90,.83),(.30,)*2,(3,)*2,(.35,)*2,120,method)
    fl=sum(w*expectation(K,(.90,.83),(.35,)*2,(3,)*2,120) for K,w in mixture(8,(.90,.83),(.30,)*2,(3,)*2,method))
    print('Exact expected service at 8 probes, EDF and flow:',ed,fl)
    assert abs(ed-fl)<1e-10
ref=BASE/'original'
old=pd.read_csv(ref/'block_bound_summary.csv.gz')
components=pd.read_csv(ref/'block_bound_components.csv.gz')
results=[]
assert len(components)==360
for row in old.itertuples():
    c=dict(main_cases())[row.scenario]
    p=c.probabilities;rate=(c.arrival_probability,)*2
    D=tuple(c.deadline_for(i) for i in range(2));E=tuple(c.epsilon_for(i) for i in range(2))
    y=b=total=0.
    for K,w in mixture(8,p,E,D,'CS'):
        total+=w
        y+=w*expectation(K,p,rate,D,120)
        e=np.prod([(1-rate[i])**(D[i]-1) for i in range(2) if K[i]])
        short=expectation(K,p,rate,D,12)
        b+=w*short*(1+9*e)
        label=str(tuple(int(k) if k else None for k in K))
        g=components[(components.scenario==row.scenario)&(components.gates==label)]
        assert set(g.block_start)==set(range(0,120,12)) and len(g)==10
        for component in g.itertuples():
            e0=e if component.block_start>0 else 1.
            got=[w,e0,short,w*e0*short]
            expected=[component.gate_probability,component.empty_start_probability,component.empty_start_expected_deliveries,component.lower_bound_term]
            assert max(abs(np.array(got)-expected))<1e-10
        results.append([row.scenario,label,w,short,expectation(K,p,rate,D,120),e])
    print(row.scenario,b,y,'MC',row.monte_carlo_mean)
    assert abs(b-row.exact_block_lower_bound)<1e-9 and abs(y-row.exact_full_policy_expectation)<1e-9 and abs(total-1)<1.e-12
    if row.scenario=='load_0.70':
        a=sum(w*bracket(K,D,p,rate,120,12) for K,w in mixture(8,p,E,D,'CS'))
        print('EDF high-load bounds',a)
        assert abs(a[0]-b)<1e-9
    if row.scenario=='load_0.35':
        assert abs(edf_mean(8,p,E,D,rate,120,'CS')-y)<1e-9
pd.DataFrame(results,columns=['scenario','gates','mass','Y12','Y120','e']).to_csv(OUT/'flow_exact.csv',index=False)
c=_freeze_config(dict(main_cases())['load_0.35'],probabilities=(.65,.55))
profiles=tuple(Profile(0,1,3,.35,p) for p in c.probabilities)
targets=(.175,.175);rac=RACExactPolicy(profiles,targets)
rows=[]
for seed in range(1348101,1348401):
    for name,r in [('L-LDF',simulate_lldf(c,seed,targets,start=10)),('RAC',rac.simulate(seed,120,start_slot=10))]:
        rows.append([seed,name,*r['offered_by_arm'],*r['delivered_by_arm']])
a=pd.DataFrame(rows,columns='seed method G1post G2post Y1 Y2'.split())
print('Flow comparators on weak links',a.groupby('method').mean())
a.to_csv(OUT/'weak_comparators.csv',index=False)
print('Per-seed check of full and post-training counts')
c=pd.read_csv(ref/'main_runs.csv.gz')
for case,cfg in main_cases():
    t=c[c.scenario==case].pivot(index='seed',columns='method',values='offered')
    for seed,values in t.iterrows():
        # common arrival uniforms for all policies in the original runs
        counts=[sum(uniform(seed,'arrival',s,i)<cfg.arrival_probability for s in slots for i in range(2)) for slots in (range(10),range(10,130))]
        assert np.array_equal(values.values,[sum(counts),counts[1],counts[1],sum(counts)])
print('Checks passed')
