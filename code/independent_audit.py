"""An independent state/action generator and an integer-valued Bellman check.
The reference computation uses no production transitions, gate tables, or DP.
The production builder is imported only to compare its executable choices.
"""
from functools import lru_cache
from itertools import product, combinations
from pathlib import Path
from math import comb
import json
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]/'data'
# State entries here are (device, units remaining, number of available slots).
# Retain chronological work by device. None is the idle action.
@lru_cache(None)
def place(window, used=0):
    if not window:
        return True
    units, lead = window[0]
    slots = [s for s in range(lead) if not used & (1 << s)]
    return any(place(window[1:], used + sum(1 << s for s in trial))
               for trial in combinations(slots, units))


def fit(z):
    return place(tuple(sorted((r,h) for i,r,h in z)))


def residual(w, j, ack):
    y = []
    for t,(i,r,h) in enumerate(w):
        u = 0 if t == j and ack else r-int(t == j)
        if u:
            y.append((i,u,h-1))
    return tuple(sorted(y))


def graph(K):
    states = [()]
    arcs = {}
    for z in states:
        for mask in range(4):
            edges = {}
            for pair in product(range(4),repeat=2):
                if any(b and (not mask & (2>>i) or not K[i] or b<K[i])
                       for i,b in enumerate(pair)):
                    continue
                w = z + tuple((i,b,3) for i,b in enumerate(pair) if b)
                if not fit(w):
                    continue
                for j in [None,*range(len(w))]:
                    n = residual(w,j,False)
                    if not fit(n):
                        continue
                    a = residual(w,j,True)
                    assert fit(a)
                    for s in [a,n]:
                        if s not in states:
                            states.append(s)
                    job = w[j] if j is not None else None
                    edges[pair,job] = (job[0] if job else 2, a,n)
            assert edges
            arcs[z,mask] = edges
    return states,arcs


def converted(z):
    return tuple(sorted((i,r,t+1) for t,i,r in z))


def key(act):
    pair,w,j = act
    return (pair, None if j == -1 else converted([w[j]])[0])


def values(K, rates, horizon=512, check=False):
    # Exact probabilities with denominator 100, masks with denominator 400.
    # A common integer denominator at depth h is 100^3 times 40000^h.
    ns, moves = graph(K)
    A,B = rates
    prob = [(20-A)*(20-B), (20-A)*B, A*(20-B), A*B]
    p = (90,83,0)
    unit = 100**3
    v = {z:sum(unit-(100-p[i])**r*100**(3-r) for i,r,h in z) for z in ns}
    score = v.copy()
    out = [0.]
    metrics = dict(states=len(ns),actions=sum(len(a) for a in moves.values()), decisions=0,
                   strictlySuboptimal=0,tiedMaxima=0,largestLocalLoss=0.,largestPolicyLoss=0.,
                   deletionTests=0,signTests=0)
    if check:
        from policy import build
        idx,actions,dec = build(K,horizon)
        assert set(map(converted,idx))==set(ns)
        cols = {converted(z):j for z,j in idx.items()}
        from dynamic import actions as raw
        states, (send, yes,no), start, group, _ = raw(K,(3,3),(.35,.35))
        production = {(z,m):{} for z,m in moves}
        for j,act in enumerate(actions):
            z,m = divmod(int(group[j]),4)
            production[converted(states[z]),m][key(act)] = (int(send[j]),converted(states[yes[j]]),converted(states[no[j]]))
        assert production==moves and len(actions)==metrics['actions']
    pairs = [(z,z[:j]+z[j+1:]) for z in ns for j in range(len(z))]
    assert all(y in v for z,y in pairs)
    for h in range(1,horizon+1):
        val = {z:0 for z in ns}
        ev = val.copy()
        if check:
            for z,y in pairs:
                assert v[z] <= unit + v[y]
            metrics['deletionTests'] += len(pairs)
        for (z,mask),edges in moves.items():
            q = {k:p[i]*(unit+v[a])+(100-p[i])*v[n] for k,(i,a,n) in edges.items()}
            best = max(q.values())
            val[z] += prob[mask]*best
            if check:
                assert all(unit+v[a]>=v[n] for i,a,n in edges.values())
                metrics['signTests'] += len(edges)
                choice = key(actions[dec[h][cols[z],mask]])
                gap = best - q[choice]
                metrics['decisions'] += 1
                metrics['tiedMaxima'] += int(sum(t==best for t in q.values())>1)
                metrics['strictlySuboptimal'] += int(gap>0)
                metrics['largestLocalLoss'] = max(metrics['largestLocalLoss'],gap/(100*unit))
                i,a,n = edges[choice]
                ev[z] += prob[mask]*(p[i]*(unit+score[a])+(100-p[i])*score[n])
        unit *= 40000
        if check:
            assert all(val[z]>=ev[z] for z in ns)
            metrics['largestPolicyLoss'] = max(metrics['largestPolicyLoss'],max(val[z]-ev[z] for z in ns)/unit)
            score = ev
        v = val
        out.append(v[()]/unit)
    return np.array(out),metrics


def gates(eps):
    # Evolve both the null and evaluation binomial masses by convolution.
    # Columns k=1,2,3 give the distribution of the smallest allowed commitment.
    p = np.array([.9,.83]+[1-eps**(1/k) for k in (1,2,3)],dtype=np.longdouble)[:,None]
    x = np.ones((5,1),dtype=np.longdouble)
    result = np.zeros((2,515,4))
    for n in range(1,515):
        b = np.zeros((5,n+1),dtype=x.dtype)
        b[:,1:] = p*x
        b[:,:-1] += (1-p)*x
        x=b
        tails = np.cumsum(x[2:,::-1],axis=1)[:,::-1]
        code = 3-np.sum(tails<=np.longdouble('.025'),axis=0)+1
        code[code==4]=0
        for k in range(4):
            result[:,n,k] = x[:2,code==k].sum(1)
    assert np.max(abs(result[:,1:].sum(2)-1))<1e-12
    return result


def audit():
    total = {}
    entries = []
    source = pd.read_csv(OUT/'design_frontier.csv')
    laws = {eps:gates(eps) for eps in (.05,.01)}
    pairs = np.asarray([(i,j) for cost in range(6,518) for i in range(3,cost-2)
                        for j in [cost-i]],dtype=int)
    a,b = pairs.T
    h = 518-a-b
    from dynamic import oracle_curve
    ref = (.90,.83)
    curve_difference = 0.
    for x,y in [(7,7),(14,14),(11,3)]:
        curves = np.zeros((4,4,513))
        for K in product(range(4),repeat=2):
            curve,counts = values(K,(x,y),check=(x,y)==(7,7))
            curves[K]=curve
            if (x,y)==(7,7):
                for k,v in counts.items():
                    total[k] = max(total.get(k,0),v) if k.startswith('largest') else total.get(k,0)+v
            baseline=oracle_curve(K,(3,3),ref,(x/20,y/20),512)
            curve_difference=max(curve_difference,float(np.max(np.abs(baseline-curve))))
        for e,pm in laws.items():
            v = np.zeros(len(pairs))
            for i,j in product(range(4),repeat=2):
                v += pm[0,a,i]*pm[1,b,j]*curves[i,j,h]
            access = np.minimum(pm[0,a,1:].sum(1),pm[1,b,1:].sum(1))
            for rule,which in [('free',a>0),('equal',a==b)]:
                for rho in range(101):
                    ok=np.flatnonzero(which & (access>=rho/100))
                    if len(ok):
                        k=ok[np.argmax(v[ok])]
                        entries.append([x/20,y/20,e,rule,rho/100,a[k],b[k],v[k],len(ok)])
    cols = ['lambda1','lambda2','eps','rule','rho']
    table = pd.DataFrame(entries,columns=cols+['i','j','value','feasible'])
    joined = table.merge(source,on=cols,how='outer',validate='one_to_one')
    assert len(joined)==len(table)==len(source)
    assert (joined.i==joined.n1).all() and (joined.j==joined.n2).all()
    joined['absError'] = abs(joined.value-joined.optimal)
    total.update(frontierRows=len(joined),designPairs=len(pairs),curveAbsError=curve_difference,
                 frontierAbsError=float(joined.absError.max()),curves=48,curveDepth=512)
    assert max(total['curveAbsError'],total['frontierAbsError'],total['largestPolicyLoss'])<1e-9
    joined.to_csv(OUT/'audit_frontier.csv',index=False)
    (OUT/'controller_audit.json').write_text(json.dumps(total,indent=2)+'\n')
    print(total)


if __name__=='__main__':
    audit()
