from pathlib import Path
import sys
OUT = FIG = r = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent/'code'))
from plot import blue, orange, teal
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
a=pd.read_csv(r/'means.csv')
b=pd.read_csv(r/'paired.csv')
df=pd.read_csv(r/'contacts.csv.gz')
assert len(df)==66000 and (df.groupby(['case','slots','seed']).offered.nunique()==1).all()
assert (df.offered==df.trainingLoss+df.closed+df.capacity+df.admitted).all()
assert (df.probes+df.attempts<=df.slots).all() and (df.delivered+df.failed==df.admitted).all()
assert (df[df.policy=='Known'].unsafe==0).all()
assert (df[df.policy.isin(['Refresh','Frozen'])].groupby(['case','slots','seed']).inbound.nunique()==1).all()
plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
f,axs=plt.subplots(1,2,figsize=(7.1,2.61))
x=np.arange(4)
for ax in axs:
 ax.spines[['right','top']].set_visible(False); ax.grid(axis='y',alpha=.23); ax.set_xticks(x,['240','480','960','1920']);ax.set_xlabel('Contact duration (slots)')
for j,(case,title) in enumerate([('pass','Strong variation'),('mild','Mild variation'),('flat','Constant')]):
 z=b[(b.case==case)&(b.comparator=='Entry')]
 axs[0].errorbar(x+(j-1)*.052,z['diff'],yerr=z.upper-z['diff'],color=[teal,orange,blue][j],marker='os^'[j],markersize=4,linestyle=['-','--',':'][j],capsize=2,label=title)
axs[0].axhline(0,color='0.3',lw=.7);axs[0].set_title('(a) Refresh minus Entry',fontsize=9.3);axs[0].set_ylabel('Change per 100 arrivals')
z=a[(a.case=='pass')&(a.policy=='Refresh')]
base=0
for v,c,title in zip([z.probes,z.service-z.openSlots,z.openSlots-z.attempts,z.attempts],['#b85217','#d2d8df','#6a99c4','#006b65'],['Probing','Both closed','Open, idle','Data attempts']):
 y=100*v/z.slots
 axs[1].bar(x,y,bottom=base,color=c,label=title,width=.72);base=base+y
axs[1].set_ylim(0,100);axs[1].set_ylabel('Contact time (%)');axs[1].set_title('(b) Refresh under strong variation',fontsize=9.3)
for j,ax in enumerate(axs):ax.legend(loc='upper center',bbox_to_anchor=(.5,-.30),ncol=2,frameon=False,fontsize=8.5,columnspacing=.9,handlelength=1.6)
f.subplots_adjust(left=.08,right=.99,top=.89,bottom=.36,wspace=.32)
f.savefig(FIG/'Mobility_Contact.pdf',bbox_inches='tight',pad_inches=.03)
