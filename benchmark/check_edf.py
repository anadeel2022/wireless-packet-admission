"""Recheck TMC EDF from the random tapes and an independent packet ledger."""
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np
import pandas as pd
from paths import BASE, OUT, ROOT
from model import table, select, execute, feasible
from experiment import designs, Design
sys.path.insert(0,str(BASE/'benchmark_code'))
from evidence_iot.environment import uniform
from evidence_iot.simulation import Config, simulate
def replay(g):
    weak = g.name=='weak'
    H=g.T-g.F
    rows=[]
    for seed in (range(1348101,1348401) if weak else range(g.start,g.start+g.reps)):
        if weak:
            S=[sum(uniform(seed,'channel',t,0,i)<g.p[i] for t in range(-6+i,10,2)) for i in range(2)]
            arrivals=np.array([[uniform(seed,'arrival',t,i)<g.rate for i in range(2)] for t in range(g.T)])
            train=arrivals[:10].sum()
            arrivals=arrivals[10:]
            U=np.array([[uniform(seed,'channel',t,0,i) for i in range(2)] for t in range(10,132)])
        else:
            rng=np.random.default_rng(seed)
            S=(rng.random((g.n,2))<g.p).sum(0)
            train=rng.binomial(g.F*2,g.rate)
            arrivals=rng.random((H,2))<g.rate
            U=rng.random((H+g.d-1,2))
        for method in (['CP','CS','MLE','True'] if weak else ['CP']):
            K=[int(table(g.n,g.alpha,method,p,g.eps,g.d)[1][s]) for p,s in zip(g.p,S)]
            z=[];A=[0,0];F=[0,0];ledger={}
            delivered=early=attempts=drain=0
            for t in range(H+g.d-1):
                if t<H:
                    for i in (t%2,1-t%2):
                        if arrivals[t,i]:
                            z,j=select(z,[i],K,[g.d]*2,t)
                            if j:
                                assert j==[i] and (t+g.d-1,i) not in ledger and K[i]>0
                                A[i]+=1
                                ledger[t+g.d-1,i]=[K[i],0]
                            assert feasible(z,t)
                if z:
                    due,i,r=z[0]
                    assert (due,i)==min(ledger) and t<=due
                    entry=ledger[due,i]
                    assert r==entry[0]-entry[1]>0
                    entry[1]+=1;attempts+=1;drain+=int(t>=H)
                    ack=U[t,i]<g.p[i]
                    if ack or r==1:
                        delivered+=int(ack);early+=int(ack and r>1)
                        if not ack:
                            F[i]+=1
                            assert entry[0]==entry[1]
                        del ledger[due,i]
                    z=execute(z,ack)
                assert feasible(z,t+1) and len(z)==len(ledger)
            assert not ledger and not z and sum(A)==delivered+sum(F)
            rows.append([seed,method,train+arrivals.sum(),sum(A),sum(F),*K,*A,*F,delivered,attempts,early,drain])
    df=pd.DataFrame(rows,columns='seed method offered admitted failed K1 K2 A1 A2 F1 F2 delivered attempts earlyACK drainAttempts'.split())
    if weak:
        df.to_csv(OUT/'weak_edf.csv',index=False)
    else:
        old=pd.read_csv(ROOT/'data'/'runs'/(g.name+'.csv.gz')).query('method=="CP"')
        keys=['seed','offered','admitted','failed','delivered','attempts','earlyACK','drainAttempts']
        assert np.array_equal(df[keys].values,old[keys].values)
        return [g.name,len(df),*df[keys[1:]].sum().tolist()]
def weak_flow():
    c=Config(probabilities=(.65,.55),slots=130,training_slots=6,production_training_slots=10,training_budget=16,single_radio=True,device_deadlines=(3,3),device_epsilons=(.3,.3),arrival_probability=.35,delta=.05,admission_order='rotate')
    raw=pd.read_csv(BASE/'original/sensitivity_runs.csv.gz').query('level=="0.65_0.55"')
    rows=[]
    for r in raw.itertuples():
        method='CS' if r.method.startswith('Confidence') else 'MLE'
        pol='cs_beta_train_freeze' if method=='CS' else 'plugin_train_freeze'
        v,rec=simulate(c,pol,r.seed,audit=True)
        assert [v['offered'],v['admitted'],v['delivered'],v['failed']]==[r.offered,r.admitted,r.deliveries,r.failed_admitted]
        K=[int(table(8,.025,method,p,.30,3)[1][s]) for p,s in zip(c.probabilities,v['final_successes'])]
        A=[j['admitted'] for j in v['class_metrics']]
        F=[j['failed'] for j in v['class_metrics']]
        assert all(q['reserved']==K[q['arm']] for q in rec if 'reserved' in q)
        rows.append([r.seed,method,*K,*A,*F])
    df=pd.DataFrame(rows,columns='seed method K1 K2 A1 A2 F1 F2'.split())
    df.to_csv(OUT/'weak_flow.csv',index=False)
    return df
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        tasks=[pool.submit(replay,g) for g in designs()[1:9]]
        weak=pool.submit(replay,Design('weak',1,p=(.65,.55),n=8,T=130,eps=.3,reps=300))
        old=weak_flow()
        weak.result()
        df=pd.DataFrame([x.result() for x in tasks],columns='setting runs offered admitted failed delivered attempts earlyACK drainAttempts'.split())
    df.to_csv(OUT/'ledger.csv',index=False)
    print(df.sum(numeric_only=True))
    e=pd.read_csv(OUT/'weak_edf.csv')
    compare=e.merge(old,on=['seed','method'],suffixes=('_edf','_flow'),validate='one_to_one')
    assert len(compare)==600 and all((compare[k+'_edf']==compare[k+'_flow']).all() for k in ('K1','K2'))
    z=[]
    for scheduler,source in [('EDF',e),('Flow',old)]:
        for rule,a in source.groupby('method'):
            for j in ('1','2'):
                k=a['K'+j]
                A=a['A'+j].sum();F=a['F'+j].sum()
                z.append([scheduler,rule,j,len(a),(k>0).sum(),(k==1).sum(),A,F,100*F/A if A else np.nan])
    x=pd.DataFrame(z,columns='scheduler method device runs open unsafe admitted failed percent'.split())
    x.to_csv(OUT/'weak_summary.csv',index=False,na_rep='undefined')
    print(x.to_string(index=False))
