"""Vector figures. All plotted coordinates come from the numeric outputs."""
from model import BASE, OUT
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib.patches import Patch
FIG = BASE/'paper'/'figures'
FIG.mkdir(parents=True, exist_ok=True)
blue, teal, orange, purple, slate = '#1858A1', '#007968', '#BA4A17', '#754892', '#344855'
plt.rcParams.update({
    'font.size':9.1,
    'font.family':'DejaVu Sans',
    'axes.labelsize':9.1,
    'axes.titlesize':9.3,
    'axes.titleweight':'semibold',
    'axes.spines.right':False,
    'axes.spines.top':False,
    'axes.edgecolor':'#84919A',
    'axes.labelcolor':'#192D3A',
    'xtick.color':'#233745',
    'ytick.color':'#233745',
    'axes.titlecolor':'#172B38',
    'xtick.labelsize':8.5,
    'ytick.labelsize':8.5,
    'xtick.major.size':3,
    'ytick.major.size':3,
    'legend.fontsize':8.6,
    'pdf.fonttype':42,
    'axes.linewidth':.7,
    'lines.linewidth':1.65,
    'lines.markersize':4.5
})


def pair(ylabel, labels, sz=(7.03, 2.55), share=True):
    fig, axes = plt.subplots(1, 2, figsize=sz, sharey=share)
    fig.subplots_adjust(left=.078, right=.982, wspace=.14 if share else .32, bottom=.268, top=.849)
    for a, name in zip(axes, labels):
        a.set_title(name, pad=6)
        a.set_axisbelow(True)
        a.grid(axis='y', color='#DDE4EA', linewidth=.6)
        a.margins(x=.025)
    axes[0].set_ylabel(ylabel)
    return fig, axes


def save(fig, axes, name, ncol, handles=None):
    if handles is None:
        handles = axes[0].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.52, .0), frameon=False, ncol=ncol, columnspacing=1.5, handletextpad=.55, handlelength=2.4, borderaxespad=.1)
    fig.savefig(FIG/(name + '.pdf'), bbox_inches='tight', pad_inches=.035)
    plt.close(fig)


def read(s):
    return pd.read_csv(OUT/(s + '.csv'))


def styles():
    return [('CP', 'CP', blue, '-'), ('CS', 'CS', orange, '--'), ('MLE', 'MLE', purple, '-.'), ('True', 'Known', teal, ':')]


def frontier():
    x = read('design_frontier').query('lambda1==.35')
    fig, ax = pair('Mean timely deliveries', ['(a) Failure target 5%', '(b) Failure target 1%'], share=False)
    for a, e in zip(ax, [.05, .01]):
        for mode, l, c, ls in [('free', 'Flexible allocation', blue, '-'), ('equal', 'Equal allocation', orange, '--')]:
            d = x[(x.eps == e)&(x.rule == mode)]
            a.step(d.rho*100, d.optimal, where='post', color=c, ls=ls, label=l)
            a.scatter(100*d.rho.iloc[-1], d.optimal.iloc[-1], s=16, color=c, zorder=3)
        a.set_xlabel('Required opening probability (%)')
    ax[0].set(xlim=(0, 100), xticks=[0, 20, 40, 60, 80, 100], ylim=(175, 225), yticks=[180, 190, 200, 210, 220])
    ax[1].set(xlim=(0, 70), xticks=[0, 10, 20, 30, 40, 50, 60, 70], ylim=(0, 135), yticks=[0, 30, 60, 90, 120])
    ax[1].annotate('50% requirement', xy=(50, 54.17), xytext=(30, 106), fontsize=8.5, color=slate, arrowprops=dict(arrowstyle='->', color=slate, lw=.85))
    save(fig, ax, 'Training_Allocation', 2)


def targets():
    x = read('target')
    fig, ax = pair('Timely delivery (%)', ['(a) 8 observations per link', '(b) 64 observations per link'])
    for a, n in zip(ax, [8, 64]):
        for m, l, c, ls in styles():
            d = x[(x.n == n)&(x.method == m)]
            a.step(d.eps*100, d.greedyShare*100, where='post', label=l, c=c, ls=ls)
        a.set_xscale('log')
        a.set(xlim=(.10, 50), ylim=(-2, 95), yticks=[0, 20, 40, 60, 80], xlabel='Failure target (%)')
        a.set_xticks([.1, .5, 1, 5, 10, 30], ['0.1', '0.5', '1', '5', '10', '30'])
        a.xaxis.set_minor_formatter(NullFormatter())
    save(fig, ax, 'Sensitivity', 4)


def main():
    y = read('aggregate')
    fig, ax = pair('Share of generated packets (%)', ['(a) Failure target 5%', '(b) Failure target 1%'], (7.05, 2.70))
    fig.subplots_adjust(left=.085, bottom=.218)
    categories = [('delivered', 'Delivered', blue), ('failed', 'Exhausted', '#B1382C'), ('capacity', 'Capacity', '#DB9448'), ('closed', 'Closed gate', '#8274AA'), ('training', 'Training', '#CCD8DF')]
    for a, scenario in zip(ax, ['main', 'strict']):
        g = y[y.scenario == scenario].set_index('method').loc[['CS', 'CP', 'MLE', 'True']]
        xx = np.arange(4)
        bottom = np.zeros(4)
        for key, label, c in categories:
            val = g[key].to_numpy()/g.offered.to_numpy()*100
            a.bar(xx, val, width=.72, color=c, bottom=bottom, label=label)
            if key == 'delivered':
                for j, b in enumerate(val):
                    if b < 10:
                        a.annotate(f'{b:.1f}', xy=(j, b/2), xytext=(j, 12), fontsize=8.5, color='white', fontweight='semibold', ha='center', arrowprops=dict(arrowstyle='-', color='white', lw=.9))
                    else:
                        a.text(j, b/2, f'{b:.1f}', fontsize=8.5, color='white', fontweight='semibold', ha='center', va='center')
            bottom += val
        a.set(ylim=(0, 100), xticks=xx, xticklabels=['CS', 'CP', 'MLE', 'Known'], yticks=[0, 25, 50, 75, 100])
    save(fig, ax, 'Main_Comparison', 5, [Patch(color=c, label=l) for k, l, c in categories])


def failures():
    y = read('aggregate')
    fig, a = plt.subplots(figsize=(3.47, 2.65))
    labels = ['Sparse, 5%', 'Main, 5%', 'Heavy, 5%', 'Main, 1%']
    for j, (m, l, c, ls) in enumerate(styles()):
        x = y[y.method == m].set_index('scenario').loc[['sparse', 'main', 'heavy', 'strict']]
        v = x.exhaustion.to_numpy()*100
        err = np.vstack([v - x.exhaustionLo*100, x.exhaustionHi*100 - v])
        a.errorbar(v, np.arange(4)[::-1] + (.21 - .14*j), xerr=err, fmt=['o', 's', '^', 'D'][j], capsize=2, mec=c, mfc='white' if j in [1, 3] else c, ms=3.8, lw=1.2, c=c, label=['CP', 'CS', 'MLE', 'Known'][j])
    for k,t in enumerate([1,5,5,5]):
        a.plot([t,t],[k-.32,k+.32],ls='--',color=slate,lw=1.4,label='Target' if k==0 else None)
    a.set(xlabel='Failed among admitted (%)', yticks=np.arange(4)[::-1], yticklabels=labels, xlim=(-.08, 5.28), ylim=(-.45, 3.45))
    a.grid(axis='x', color='#DDE4EA', lw=.6)
    a.set_axisbelow(True)
    fig.subplots_adjust(left=.25, right=.985, top=.975, bottom=.337)
    fig.legend(frameon=False, ncol=3, loc='lower center', handlelength=1.3, columnspacing=1.25, borderaxespad=.1)
    fig.savefig(FIG/'Empirical_Reliability.pdf', bbox_inches='tight', pad_inches=.035)
    plt.close(fig)


def blocks():
    v = read('blocks').query('rate==.7')
    fig, a = plt.subplots(figsize=(3.46, 2.54))
    xx = np.arange(len(v))
    a.fill_between(xx, v.lower, v.upper, alpha=.13, color=blue)
    for key, l, c, ls, mark in [('upper', 'Upper', teal, '--', '^'), ('full', 'Full horizon', slate, ':', ''), ('lower', 'Lower', blue, '-', 'o'), ('emptyLower', 'Empty only', orange, '-.', 's')]:
        a.plot(xx, v[key], label=l, color=c, ls=ls, marker=mark, ms=3.4)
    a.set(xticks=xx, xticklabels=v.length, ylim=(0, 95), yticks=[0, 20, 40, 60, 80], xlabel='Block length (slots)', ylabel='Mean deliveries')
    a.grid(axis='y', color='#DDE4EA', lw=.6)
    a.set_axisbelow(True)
    a.margins(x=.02)
    fig.subplots_adjust(left=.175, right=.97, top=.97, bottom=.365)
    fig.legend(frameon=False, ncol=2, loc='lower center', handlelength=2.3, columnspacing=2, borderaxespad=.1)
    fig.savefig(FIG/'Restricted_Block_Bound.pdf', bbox_inches='tight', pad_inches=.035)
    plt.close(fig)


def scale():
    y = read('aggregate')
    fig, ax = pair('Timely delivery (%)', ['(a) Post-training arrivals', '(b) All generated packets'], (7.03, 2.6))
    for a, metric in zip(ax, ['postService', 'service']):
        for m, lab, c, ls, mark in [('fixed', r'Fixed load, $\delta/m$', blue, '-', 'o'), ('constant', r'Fixed load, $\delta/64$', orange, '--', 's'), ('stress', r'Fixed per device, $\delta/m$', teal, '-.', '^')]:
            x = y[(y.method == 'CP')&y.scenario.str.startswith(m)]
            a.plot(range(len(x)), x[metric]*100, marker=mark, ls=ls, c=c, label=lab)
        a.set(ylim=(0, 100), xticks=np.arange(6), xticklabels=[2, 4, 8, 16, 32, 64], xlabel='Devices')
    save(fig, ax, 'Device_Scale', 3)


def sample():
    x = read('training').query('rate==.35')
    fig, ax = pair('Timely delivery (%)', ['(a) Failure target 5%', '(b) Failure target 1%'])
    for a, e in zip(ax, [.05, .01]):
        for m, l, c, ls in styles()[:2]:
            r = x[(x.method == m)&(x.eps == e)]
            a.plot(r.n, 100*r.greedyShare, c=c, ls=ls, label=l, lw=1.1)
            row = r.loc[r.greedyShare.idxmax()]
            a.scatter(row.n, row.greedyShare*100, color=c, s=13, zorder=4)
            a.annotate(f'{int(row.n)}', xy=(row.n, row.greedyShare*100), xytext=(5, 2), textcoords='offset points', color=c, fontsize=8.6)
        a.set(xticks=[3, 50, 100, 150, 200, 250], xlim=(3, 258), ylim=(-1, 68), xlabel='Observations per link')
    save(fig, ax, 'Training_Length', 2)


def network():
    y = read('allocation_devices')
    fig, ax = pair('Qualification (%)', ['(a) Qualification probability', '(b) Timely delivery by device'], share=False)
    for a, key in zip(ax, ['exactOpen', 'service']):
        for m,l,c,ls,mk in [('individual','Qualification quotas',blue,'-','o'),('gap','Inverse gap squared',teal,'-.','^'),('matched','Balanced',orange,'--','s')]:
            x = y[(y.profile=='reference')&(y.design==m)&(y.gate=='CP')].sort_values('p')
            a.plot(x.p,100*x[key],marker=mk,ls=ls,c=c,label=l,ms=4)
        a.set(xticks=[.80,.84,.88,.92,.95],xlabel='Link success probability')
    ax[0].axhline(90,ls=':',lw=.9,c=slate,zorder=1)
    ax[0].set(ylim=(55,103),yticks=[60,70,80,90,100])
    ax[1].set(ylim=(24,51),yticks=[25,30,35,40,45,50],ylabel='Timely delivery (%)')
    save(fig,ax,'Per_Device',3)


def comparison():
    y=read('random_pairs')
    fig,ax=pair('Gain per 100 arrivals', ['(a) All generated traffic','(b) Lowest reference probability'],sz=(7.03,2.62),share=False)
    for a,key in zip(ax,['full','last']):
        for m,l,c,mk,dx in [('matched','Quotas minus balanced',blue,'o',-.085),('gap','Quotas minus inverse gap squared',teal,'s',.085)]:
            x=y[y.other==m].sort_values('m')
            err=np.array([x[key]-x[key+'Lo'],x[key+'Hi']-x[key]])*100
            a.errorbar(np.arange(4)+dx,100*x[key],yerr=err,fmt=mk,color=c,capsize=3,lw=1.4,ms=4.5,label=l)
        a.set(xlim=(-.45,3.45),xticks=range(4),xticklabels=[2,4,8,16],xlabel='Devices')
    ax[0].set(ylim=(0,2.8),yticks=[0,.5,1,1.5,2,2.5])
    ax[1].set(ylim=(0,20.5),yticks=[0,5,10,15,20],ylabel='Gain per 100 arrivals')
    h,l=ax[0].get_legend_handles_labels()
    fig.legend(h,l,loc='lower center',bbox_to_anchor=(.52,.0),frameon=False,ncol=2,columnspacing=1.8,handletextpad=.35,borderaxespad=.1)
    fig.savefig(FIG/'Profile_Comparison.pdf',bbox_inches='tight',pad_inches=.035)
    plt.close(fig)


def dispatch():
    y=read('dispatch_pairs')
    z=read('dispatch_devices')
    fig,ax=pair('Change per 100 arrivals', ['(a) Mixed deadlines','(b) Device effects at load 1.40'],sz=(7.03,2.67),share=False)
    fig.subplots_adjust(left=.105,right=.99,wspace=.36)
    a,b=ax
    a.axhline(0,lw=.9,color=slate,ls=':')
    for m,l,c,mk,dx in [('LLDF','L-LDF',blue,'o',-.075),('FAMIX','FAMIX-MS',teal,'s',.075)]:
        x=y[(y.base=='EDF')&y.protected&(y["info"]=="sample")&(y.comparator==m)&y.guarded&y.case.str.startswith('mixed')].sort_values('case')
        err=np.array([x.hi-x['diff'],x['diff']-x.lo])*100
        a.errorbar(np.arange(3)+dx,-100*x['diff'],yerr=err,fmt=mk,capsize=3,c=c,lw=1.4,ms=4.5,label=l)
    a.set(xlim=(-.4,2.4),xticks=range(3),xticklabels=['0.28','0.70','1.40'],ylim=(-.085,.085),yticks=[-.08,-.04,0,.04,.08],xlabel='Arrivals per slot')
    base=z[(z.case=='mixed2')&z.guarded&(z.policy=='EDF')].sort_values('device').delivery.to_numpy()
    b.axhline(0,lw=.9,color=slate,ls=':')
    for m,l,c,mk,dx in [('LLDF','L-LDF',blue,'o',-.115),('FAMIX','FAMIX-MS',teal,'s',.115)]:
        x=z[(z.case=='mixed2')&z.guarded&(z.policy==m)&(z['info']=='sample')].sort_values('device')
        delta=100*(x.delivery.to_numpy()-base)
        b.vlines(x.device+dx,0,delta,color=c,lw=1.3)
        b.plot(x.device+dx,delta,label=l,ls='none',color=c,marker=mk,ms=4)
    b.set(xlim=(.55,8.45),xticks=range(1,9),ylim=(-1.6,1.6),yticks=[-1.5,-.75,0,.75,1.5],xlabel='Device index',ylabel='Change per 100 arrivals')
    save(fig,ax,'Scheduler_Comparison',2,b.get_legend_handles_labels()[0])


def persistence():
    y=read('persistence')
    fig,ax=pair('Timely delivery (%)',['(a) Service over all arrivals','(b) Exhaustion among admissions'],sz=(7.03,2.7),share=False)
    fig.subplots_adjust(bottom=.305)
    for a,metric in zip(ax,['service','failure']):
        for d,r,l,c,mk,ls in [(3,'unadjusted','Unadjusted, 3 slots',slate,'x','--'),(3,'conditional','Adjusted, 3 slots',blue,'o','-'),(5,'unadjusted','Unadjusted, 5 slots',orange,'^',':'),(5,'conditional','Adjusted, 5 slots',teal,'s','-.')]:
            x=y[(y.deadline==d)&(y.policy==r)]
            xx=x.retention.to_numpy()
            a.plot(xx,100*x[metric],label=l,color=c,marker=mk,ls=ls,ms=4)
            lo,hi=('lo','hi') if metric=='service' else ('failLo','failHi')
            a.fill_between(xx,100*x[lo].to_numpy(),100*x[hi].to_numpy(),color=c,alpha=.09,linewidth=0)
        a.set(xticks=np.arange(7)*.1,xlabel='State retention probability')
    ax[0].set(ylim=(-2,70),yticks=[0,15,30,45,60])
    ax[1].axhline(5,color=slate,ls='--',lw=.8)
    ax[1].set(ylim=(0,6.5),yticks=range(7),ylabel='Exhaustion (%)')
    save(fig,ax,'Channel_Persistence',2)


if __name__=='__main__':
    frontier()
    targets()
    main()
    failures()
    blocks()
    scale()
    sample()
    network()
    comparison()
    dispatch()
    persistence()

