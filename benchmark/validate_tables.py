"""Reconcile the reported totals independently from the saved analysis tables."""
from paths import BASE, OUT, ROOT
import pandas as pd
import numpy as np
import csv
from pathlib import Path
print('Original records and denominators')
a=pd.read_csv(OUT/'comparison.csv')
assert len(a)==16
assert np.array_equal(a.G.values.reshape(4,4),np.repeat([[7735],[90621],[182024],[90621]],4,axis=1))
assert np.array_equal(a.Gpost.values.reshape(4,4),np.repeat([[7152],[83623],[167984],[83623]],4,axis=1))
assert np.allclose(a.deliveries_mean,a.deliveries1_mean+a.deliveries2_mean)
assert np.allclose(a.deliveries_mean,a.deliveries/1000)
assert np.allclose(a.full_pct,100*a.deliveries/a.G)
r=a[a.method.isin(['CS','MLE'])]
assert list(r[['admitted','failed_admitted','deliveries']].sum())==[470508,40040,430468]
assert np.allclose(r.admitted-r.failed_admitted,r.deliveries)
j=a[(a.scenario=='load_0.35')&(a.method=='CS')].iloc[0]
assert np.allclose([j.deliveries1_mean,j.deliveries2_mean,j.deliveries_mean],[28.329,19.940,48.269])
c=pd.read_csv(OUT/'contrasts.csv').set_index('scenario')
assert np.allclose(c.loc['load_0.35'].round(3),[-23.236,-24.39,-22.082])
risk=pd.read_csv(OUT/'reliability.csv')
assert len(risk)==16
for row in r.itertuples():
    pair=risk[(risk.scenario==row.scenario)&(risk.rule==row.method)]
    assert pair.admitted.sum()==row.admitted and pair.failed.sum()==row.failed_admitted
assert list(risk.iloc[-1][['admitted','failed','target']])==[40214,7312,35]
assert np.allclose(risk.iloc[-1][['percent','lo','hi']].astype(float).round(2),[18.18,17.63,18.74])
print('All four policies, paired differences and 16 device failure fractions agree.')
s=pd.read_csv(OUT/'sweeps.csv',na_values='undefined')
assert len(s)==26 and (s.offered==27258).all()
assert (s.H==136-s.probes).all()
assert np.array_equal(s.admitted==0,s.failure_pct.isna())
t=s.query('axis=="training_budget" and probes==16')
assert np.allclose(t['mean'].round(3),[49.497,71.423])
scale=pd.read_csv(OUT/'scale.csv')
assert np.allclose(scale[scale.devices.isin([2,6])].fraction.round(3),[.633,.919,.132,.664])
assert np.allclose(scale[scale.devices.isin([2,6])].pooled_fraction.round(3),[.631,.919,.132,.662])
print('All 13 sensitivity settings and 4 network sizes passed.')
y=pd.read_csv(OUT/'ledger.csv')
assert list(y[['runs','admitted','failed','delivered','attempts','drainAttempts']].sum())==[8000,982324,5504,976820,1115689,519]
q=pd.read_csv(OUT/'weak_summary.csv')
for i,v in q[q.scheduler=='Flow'].iterrows():
    k=q[(q.scheduler=='EDF')&(q.method==v.method)&(q.device==v.device)].iloc[0]
    assert v.open==k.open and v.unsafe==k.unsafe
c=pd.read_csv(OUT/'weak_comparators.csv').groupby('method').sum()
assert list(c.G1post-c.Y1)==[3268,1784] and list(c.G2post-c.Y2)==[3997,5070]
print('Packet ledger, weak-link decisions and expirations passed.')
u=pd.read_csv(OUT/'flow_exact.csv')
for row in pd.read_csv(BASE/'original'/'block_bound_summary.csv.gz').itertuples():
    g=u[u.scenario==row.scenario]
    assert abs(g.mass.sum()-1)<1e-12
    assert abs((g.mass*g.Y120).sum()-row.exact_full_policy_expectation)<1e-9
    assert abs((g.mass*g.Y12*(1+9*g.e)).sum()-row.exact_block_lower_bound)<1e-9
    assert (row.horizon,row.block_length)==(120,12)
print('Both horizons and all gate mixtures passed.')
x=pd.read_csv(ROOT/'scalability/exact_results.csv')
assert len(x)==78 and round((1-x.gap.max())*100,2)==97.87
z=pd.read_csv(ROOT/'scalability/scale_results.csv')
assert z.m.max()==256
print('The archived 78-case small-system summary and largest network size agree with the abstract.')
