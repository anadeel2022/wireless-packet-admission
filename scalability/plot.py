from pathlib import Path
import sys
OUT = FIG = r = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'code'))
from plot import blue, orange, teal
import numpy as np,pandas as pd,matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
f,axs=plt.subplots(2,2,figsize=(8,5.1),layout='constrained')
x=pd.read_csv(OUT/'exact_results.csv').query('T==512 and d==3')
y=pd.read_csv(OUT/'scale_results.csv').query("heterogeneous==1 and horizon=='scaled' and den==m and load==0.7 and d==3")
a,b,c,d=axs.flat
colors=[blue,orange,teal]
def line(ax,i,z,label,xx=None):
 ax.plot(np.arange(len(z)) if xx is None else xx,z,['o-','s--','^-.'][i],color=colors[i],ms=4,label=label,lw=1.6)
for i,(r,g) in enumerate(x.groupby('load')):line(a,i,100*g.gap,f'{r:.2f}',g.m)
for i,(key,label) in enumerate(zip(['quota','gap','balanced'],['Quotas','Inverse gap squared','Balanced'])):
 g=y[y.policy==key];line(d,i,100*g.weak,label)
g=y[y.policy=='quota']
for i,(v,label) in enumerate(zip([g.LP,g.upper,g.delivered],['Workload','Tighter bound','EDF'])):line(b,i,100*v/(g['T']*g.load),label)
for i,(v,label) in enumerate(zip([g.F/g['T'],g.full],['Training time','Timely delivery'])):line(c,i,100*v,label)
for ax,name,unit in zip(axs.flat,['(a) Fixed-quota service gap','(b) Service bounds and EDF','(c) Training and delivery','(d) Weakest link class'],['Gap (%)','Expected traffic (%)','Share (%)','Timely delivery (%)']):
 ax.set_title(name,fontsize=11);ax.set_ylabel(unit);ax.set_xlabel('Devices');ax.grid(axis='y',alpha=.23)
 if ax!=a:ax.set_xticks(range(6),list(g.m))
 else:ax.set_xticks(range(2,7))
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.29),ncol=3,fontsize=8.9,columnspacing=.9,handlelength=1.7,frameon=False)
f.savefig(FIG/'Scalability.pdf',bbox_inches='tight',pad_inches=.04)
