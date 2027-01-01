"""Render the original four-scenario comparison from archived, seed-level data."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from paths import BASE, OUT, ROOT
from plot import blue, teal, orange, purple, slate, FIG
bench=FIG/'benchmark'
bench.mkdir(parents=True,exist_ok=True)
cases=['load_0.03','load_0.35','load_0.70','heterogeneous']
names=['Low','Moderate','High','Mixed']
methods=['CS','MLE','L-LDF','RAC']
color=[orange,purple,blue,teal]
mk=['o','s','^','D']
X=np.arange(4)
def read(key):
    return pd.read_csv(BASE/'original'/(key+'.csv.gz'))
a=read('main_runs')
key=dict(zip(a.method.unique(),methods))
assert list(key)[0].startswith('Confidence') and list(key)[1].startswith('Matched') and 'L-LDF' in list(key)[2] and 'RAC' in list(key)[3]
a['method']=a.method.map(key)
for n in ['deliveries','admitted','failed','targets']:
    for i in range(2):
        a[n+str(i+1)]=a['device_'+n].map(lambda s:(json.loads(s) or [np.nan,np.nan])[i])
assert len(a)==16000 and not a.duplicated(['scenario','seed','method']).any()
assert (a.deliveries1+a.deliveries2==a.deliveries).all()
for i in [1,2]:
    assert (a.query('method in ["CS","MLE"]')[f'admitted{i}']-a.query('method in ["CS","MLE"]')[f'failed{i}']==a.query('method in ["CS","MLE"]')[f'deliveries{i}']).all()
g=a.pivot(index=['scenario','seed'],columns='method',values='offered')
assert a.groupby(['scenario','method']).size().eq(1000).all()
assert (g.CS==g.MLE).all() and (g['L-LDF']==g.RAC).all() and (g.CS>=g.RAC).all()
a=a.join(g[['CS','RAC']].rename(columns={'CS':'G','RAC':'Gpost'}),on=['scenario','seed'])
stats=a.groupby(['scenario','method'],sort=False)
summary=stats[['G','Gpost','deliveries','admitted','failed_admitted']].sum(min_count=1)
summary['full_pct']=summary.deliveries/summary.G*100
summary['post_pct']=summary.deliveries/summary.Gpost*100
for x in ['deliveries','deliveries1','deliveries2']:
    v=stats[x];summary[x+'_mean']=v.mean()
    summary[x+'_lo']=v.mean()-1.96*v.sem()
    summary[x+'_hi']=v.mean()+1.96*v.sem()
summary.to_csv(OUT/'comparison.csv',na_rep='NA')
assert np.allclose(summary.loc[('load_0.35','CS'),['deliveries1_mean','deliveries2_mean']].values,[28.329,19.940])
def fig(cols=2,width=7.1,h=2.18,bottom=.274,wspace=.30,share=False):
    global f,axes
    f,axes=plt.subplots(1,cols,figsize=(width,h),sharey=share,squeeze=False)
    axes=axes[0]
    f.subplots_adjust(left=.071,right=.988,bottom=bottom,top=.848,wspace=wspace)
    for ax in axes:
        ax.grid(axis='y',color='#dfe6ec',lw=.6)
        ax.set_axisbelow(True)
        ax.tick_params(pad=2)
def save(name,handles=None):
    if handles is None:handles=axes[0].get_legend_handles_labels()[0]
    f.legend(handles=handles,loc='lower center',bbox_to_anchor=(.515,0),frameon=False,ncol=len(handles),handlelength=1.7,handletextpad=.4,columnspacing=1.85,borderaxespad=.04)
    f.savefig(bench/(name+'.pdf'),bbox_inches='tight',pad_inches=.035)
    plt.close(f)
def group_bars(ax,k,title):
    for i,m in enumerate(methods):
        rows=summary.xs(m,level=1).loc[cases]
        v=rows[k+'_mean']
        ax.bar(X+(i-1.5)*.207,v,.198,yerr=rows[k+'_hi']-v,color=color[i],error_kw={'ecolor':'#192D3A','lw':.95,'capsize':1.7,'capthick':.85},label=m)
    ax.set(xticks=X,xticklabels=names,xlim=(-.54,3.54),title=title)
fig()
group_bars(axes[0],'deliveries','(a) Mean timely deliveries')
axes[0].set(ylabel='Packets per run',ylim=(0,115),yticks=[0,25,50,75,100])
df=a.pivot(index=['scenario','seed'],columns='method',values='deliveries')
d=(df.CS-df.MLE).groupby(level=0)
v=d.mean()[cases].values;err=1.96*d.sem()[cases].values
pd.DataFrame(dict(scenario=cases,mean=v,lo=v-err,hi=v+err)).to_csv(OUT/'contrasts.csv',index=False)
assert np.isclose(v[1],-23.236)
b=axes[1];b.set(xticks=X,xticklabels=names,xlim=(-.54,3.54),title='(b) CS minus MLE',ylabel='Packets per run',ylim=(-31,2),yticks=[-30,-20,-10,0])
b.axhline(0,lw=.9,color=slate)
b.errorbar(X,v,yerr=err,color=slate,capsize=3,fmt='o',ms=4.2)
for j,(w,h) in enumerate(zip(v,err)):
    b.annotate(f'−{abs(w):.3f}',(j,w-h if j==0 else w+h),xytext=(0,-11 if j==0 else 5),ha='center',textcoords='offset points',color=slate,fontsize=8.2)
save('Main_Comparison')
fig(wspace=.10,share=True)
for j,b in enumerate(axes):
    group_bars(b,'deliveries'+str(j+1),['(a) Device 1','(b) Device 2'][j])
    b.set(ylim=(0,70),yticks=[0,15,30,45,60])
axes[0].set_ylabel('Packets per run')
save('Per_Device')
s=read('sensitivity_runs');s['method']=s.method.map(key)
assert set(s.seed)==set(range(1348101,1348401))
assert len(s)==7800 and not s.duplicated(['axis','level','seed','method']).any()
assert s.groupby('seed').offered.nunique().max()==1
assert s.groupby(['axis','level','method']).size().eq(300).all()
assert s.loc[s.admitted==0,'empirical_failure_fraction'].isna().all()
levels=[['6','10','16','24','32'],['0.01','0.05','0.1'],['0.65_0.55','0.75_0.65','0.85_0.75','0.90_0.83','0.95_0.90']]
zc=s.groupby(['axis','level','method'],sort=False)
r=zc[['offered','admitted','failed_admitted','deliveries']].sum()
r['mean']=zc.deliveries.mean();r['half']=1.96*zc.deliveries.sem()
r['probes']=zc.training_attempts.first();r['H']=136-r.probes
r['full_pct']=100*r.deliveries/r.offered
r['failure_pct']=100*r.failed_admitted/r.admitted
r.to_csv(OUT/'sweeps.csv',na_rep='undefined')
assert np.allclose(r.loc[('training_budget','16'),'mean'].values,[49.49666666666667,71.42333333333333])
print(r.loc['training_budget'].round(4).to_string())
fig(3,wspace=.12,share=True,h=2.25,bottom=.338)
for j,(t,axis,title) in enumerate(zip(axes,['training_budget','confidence_delta','link_quality'],['(a) Total probes / slots left','(b) Error budget $\\delta$','(c) Link probabilities'])):
    xx=np.arange(len(levels[j]))
    for i,m in enumerate(methods[:2]):
        y=r.xs((axis,m),level=(0,2)).loc[levels[j]]
        t.errorbar(xx,y['mean'],yerr=y.half,fmt=mk[i]+['-','--'][i],color=color[i],capsize=2.4,label=m,ms=4,lw=1.38,elinewidth=1)
    labels=[[f'{u}\n{136-int(u)}' for u in levels[0]],['0.01','0.05','0.10'],[u.replace('_','\n').replace('0.','.') for u in levels[2]]][j]
    t.set(xticks=xx,xticklabels=labels,xlim=(-.34,xx[-1]+.34),title=title,ylim=(-4,85),yticks=[0,20,40,60,80])
    t.title.set_fontsize(8.9)
axes[0].set_ylabel('Packets per run')
save('Sensitivity')
s=read('scale_runs');s['method']=s.method.map(key)
assert len(s)==2400 and not s.duplicated(['devices','seed','method']).any()
assert s.groupby(['devices','seed']).offered.nunique().max()==1
assert (s.training_attempts==8*s.devices).all()
def ratio_interval(num,den,w):
    den=np.asarray(den,dtype=float);num=np.asarray(num,dtype=float)
    if not den.sum():return np.nan,np.nan,np.nan
    with np.errstate(invalid='ignore',divide='ignore'):
        boot=(w@num)/(w@den)
    return (num.sum()/den.sum(),*np.quantile(boot[np.isfinite(boot)],[.025,.975]))
def weights(n,seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),size=2000).astype(float)
z=[]
for (m,method),q in s.groupby(['devices','method']):
    q=q.sort_values('seed')
    assert list(q.seed)==list(range(2348101,2348401))
    assert (q.offered>0).all()
    ratios=q.admitted/q.offered
    avg=ratios.mean();half=1.96*ratios.sem()
    z.append([m,method,q.deliveries.mean(),1.96*q.deliveries.sem(),avg,avg-half,avg+half,q.admitted.sum()/q.offered.sum()])
z=pd.DataFrame(z,columns='devices method mean half fraction lo hi pooled_fraction'.split())
z.to_csv(OUT/'scale.csv',index=False)
fig(h=2.36,bottom=.325,wspace=.31)
for j,(t,title,ylabel) in enumerate(zip(axes,['(a) Timely deliveries','(b) Admission fraction'],['Packets per run','Admitted / generated'])):
    for i,m in enumerate(methods[:2]):
        q=z[z.method==m]
        va,er=(q['mean'],q.half) if j==0 else (q.fraction,[q.fraction-q.lo,q.hi-q.fraction])
        t.errorbar(q.devices,va,yerr=er,fmt=mk[i]+['-','--'][i],color=color[i],capsize=2.5,label=m,lw=1.45,elinewidth=1.1)
    t.set(xticks=[2,3,4,6],xlim=(1.76,6.24),xlabel='Devices',title=title,ylabel=ylabel,ylim=[(0,82),(0,1)][j])
save('Device_Scale')
fig(wspace=.10,share=True,h=2.32)
W=weights(1000,850)
z=[]
for j,t in enumerate(axes):
    for i,m in enumerate(methods[:2]):
        y=[];limits=[]
        for k,scenario in enumerate(cases):
            q=a[(a.scenario==scenario)&(a.method==m)].sort_values('seed')
            assert list(q.seed)==list(range(348101,349101))
            F=q['failed'+str(j+1)];A=q['admitted'+str(j+1)]
            risk,lo,hi=np.array(ratio_interval(F,A,W))*100
            target=100*q['targets'+str(j+1)].values
            assert np.allclose(target,30 if k<3 else [55,35][j])
            z.append([scenario,m,j+1,A.sum(),F.sum(),risk,lo,hi,target[0]])
            y.append(risk);limits.append([risk-lo,hi-risk])
        t.bar(X+(i-.5)*.345,y,.32,color=color[i],label=m,yerr=np.array(limits).T,error_kw={'ecolor':'#0E2333','lw':1,'capsize':2,'capthick':.95})
    for k,target in enumerate([30,30,30,[55,35][j]]):
        t.plot([k-.34,k+.34],[target]*2,color=slate,lw=1.6)
        t.text(k,target+1.9,str(target)+'%',ha='center',fontsize=8.4,color=slate)
    t.set(xticks=X,xticklabels=names,xlim=(-.54,3.54),title=['(a) Device 1','(b) Device 2'][j],ylim=(0,64),yticks=[0,15,30,45,60])
axes[0].set_ylabel('Exhaustion (%)')
assert z[-1][:5]==['heterogeneous','MLE',2,40214,7312]
axes[1].text(3.14,20.6,f'{z[-1][5]:.2f}%',fontsize=8.4,color=purple,ha='center',fontweight='bold')
save('Empirical_Reliability',[Patch(color=orange,label='CS'),Patch(color=purple,label='MLE'),Line2D([],[],color=slate,label='Failure target')])
pd.DataFrame(z,columns='scenario rule device admitted failed percent lo hi target'.split()).to_csv(OUT/'reliability.csv',index=False)
r=read('block_bound_summary').set_index('scenario').loc[cases]
assert np.allclose(r.monte_carlo_mean,summary.xs('CS',level=1).loc[cases].deliveries_mean)
assert np.allclose(r.exact_block_lower_bound/r.exact_full_policy_expectation,r.bound_to_exact_ratio)
assert (r.horizon==120).all() and (r.block_length==12).all()
fig(1,h=2.05,bottom=.278)
t=axes[0]
for j,(k,lab,c) in enumerate(zip(['exact_block_lower_bound','exact_full_policy_expectation','monte_carlo_mean'],['Lower bound','Exact expectation','Monte Carlo mean'],[orange,blue,teal])):
    t.bar(X+(j-1)*.242,r[k],width=.227,color=c,label=lab)
for i,ratio in enumerate(r.bound_to_exact_ratio):
    t.text(i,max(r.exact_full_policy_expectation.iloc[i],r.monte_carlo_mean.iloc[i])+3,f'Ratio {ratio:.3f}',ha='center',color=slate,fontsize=8.8)
t.set(xticks=X,xticklabels=names,ylim=(0,96),ylabel='Packets per run',xlim=(-.52,3.52),yticks=[0,20,40,60,80])
f.subplots_adjust(top=.985)
save('Restricted_Block_Bound')
