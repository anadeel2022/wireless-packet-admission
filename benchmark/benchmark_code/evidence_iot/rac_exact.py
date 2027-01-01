"""Exact RAC occupancy-measure benchmark for small periodic deadline systems.

This is the finite-state implementation of the RAC optimal scheduler in
Deng et al., IEEE/ACM Transactions on Networking, 2017. Complexity grows
exponentially in the total deadline state dimension, so it is restricted to
small systems and intended as an oracle benchmark, not a scalable scheduler.
"""
from __future__ import annotations

from itertools import product
from math import lcm
from typing import Sequence

from .environment import uniform
from .rac_approx import Profile


def _joint_transition(state, action, profiles, phase):
    """Distribution of next phase's joint post-arrival packet state."""
    n=len(profiles)
    per_arm=[]
    for k,p in enumerate(profiles):
        mask=state[k]
        if action==k and mask:
            bit=mask & -mask
            branches=((mask^bit,p.success_probability),(mask,1-p.success_probability))
        else:
            branches=((mask,1.0),)
        shifted={}
        for s,mass in branches:
            s >>= 1
            shifted[s]=shifted.get(s,0.0)+mass
        per_arm.append(shifted)
    out={}
    for shifted_states in product(*(tuple(d.items()) for d in per_arm)):
        base=tuple(x[0] for x in shifted_states)
        mass=1.0
        for _,prob in shifted_states: mass*=prob
        possibilities=[(base,mass)]
        next_slot=phase+1
        for k,p in enumerate(profiles):
            due=(next_slot>=p.offset and (next_slot-p.offset)%p.period==0)
            if not due: continue
            bit=1<<(p.deadline-1); b=p.arrival_probability
            expanded=[]
            for st,m in possibilities:
                no=list(st);expanded.append((tuple(no),m*(1-b)))
                yes=list(st);yes[k]|=bit;expanded.append((tuple(yes),m*b))
            possibilities=expanded
        for st,m in possibilities:
            out[st]=out.get(st,0.0)+m
    return out


class RACExactPolicy:
    """Solve and simulate the small-system finite-state RAC benchmark."""
    def __init__(self, profiles: Sequence[Profile], targets: Sequence[float],
                 *, max_joint_states: int=10000, action_smoothing: float=1e-8):
        try:
            import numpy as np
            from scipy.optimize import linprog
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("Exact RAC LP requires numpy and scipy") from exc
        self.np=np
        self.profiles=tuple(profiles);self.targets=tuple(float(x) for x in targets)
        if not self.profiles or len(self.profiles)!=len(self.targets):
            raise ValueError("profiles and targets must have equal positive length")
        for p in self.profiles:p.validate()
        self.n=len(self.profiles)
        if any(not 0<q<=1 for q in self.targets):raise ValueError("targets must be in (0,1]")
        self.period=lcm(*(p.period for p in self.profiles))
        self.states=tuple(product(*(range(1<<p.deadline) for p in self.profiles)))
        if len(self.states)>max_joint_states:
            raise ValueError(f"joint state count {len(self.states)} exceeds limit {max_joint_states}")
        if not 0<=action_smoothing<1:raise ValueError("invalid action_smoothing")
        self.action_smoothing=float(action_smoothing)
        self.index={};meta=[]
        for t in range(self.period):
            for s in self.states:
                for a in range(len(self.profiles)):
                    self.index[t,s,a]=len(meta);meta.append((t,s,a))
        nv=len(meta); eq_rows=[];eq_rhs=[]
        # Periodic occupation-measure flow conservation and normalization.
        for t in range(self.period):
            prev=(t-1)%self.period
            for dest in self.states:
                row=np.zeros(nv)
                for a in range(self.n):row[self.index[t,dest,a]]+=1
                for s in self.states:
                    for a in range(self.n):
                        prob=_joint_transition(s,a,self.profiles,prev).get(dest,0.0)
                        if prob:row[self.index[prev,s,a]]-=prob
                eq_rows.append(row);eq_rhs.append(0.0)
            row=np.zeros(nv)
            for s in self.states:
                for a in range(self.n):row[self.index[t,s,a]]=1.0
            eq_rows.append(row);eq_rhs.append(1.0)
        # Target timely throughput lower bounds.
        ub_rows=[];ub_rhs=[]
        for k,p in enumerate(self.profiles):
            row=np.zeros(nv)
            for t in range(self.period):
                for s in self.states:
                    if s[k]:row[self.index[t,s,k]]-=p.success_probability/self.period
            ub_rows.append(row);ub_rhs.append(-self.targets[k])
        # Equal-weight utility maximization within the requested feasible set.
        c=np.zeros(nv)
        for j,(t,s,a) in enumerate(meta):
            if s[a]:c[j]=-self.profiles[a].success_probability/self.period
        result=linprog(c,A_ub=np.asarray(ub_rows),b_ub=np.asarray(ub_rhs),
                       A_eq=np.asarray(eq_rows),b_eq=np.asarray(eq_rhs),
                       bounds=(0,None),method='highs')
        self.lp_status=result.message
        if not result.success:raise ValueError(f"Exact RAC target LP failed: {result.message}")
        residual=np.max(np.abs(np.asarray(eq_rows)@result.x-np.asarray(eq_rhs)))
        if residual>1e-8:raise ArithmeticError(f"LP equality residual {residual}")
        x=result.x; self.action_probabilities=[]
        self.zero_occupancy_states=0
        for t in range(self.period):
            table={}
            for s in self.states:
                v=np.array([x[self.index[t,s,a]] for a in range(self.n)])
                z=float(v.sum())
                if z>1e-14:
                    v=v/z
                    v=(1-self.action_smoothing)*v+self.action_smoothing/self.n
                else:
                    v=np.full(self.n,1/self.n);self.zero_occupancy_states+=1
                table[s]=v
            self.action_probabilities.append(table)
        self.lp_throughput=tuple(
            sum(self.profiles[k].success_probability*x[self.index[t,s,k]]
                for t in range(self.period) for s in self.states if s[k])/self.period
            for k in range(self.n))

    def simulate(self,seed:int,slots:int,*,start_slot:int=0,return_trace:bool=False):
        if slots<1:raise ValueError("slots must be positive")
        if start_slot<0:raise ValueError("start_slot must be nonnegative")
        queues=[[] for _ in self.profiles]
        offered=[0]*self.n;delivered=[0]*self.n;attempts=[0]*self.n;trace=[]
        end_slot=start_slot+slots
        for t in range(start_slot,end_slot+max(p.deadline for p in self.profiles)-1):
            for q in queues:q[:]=[j for j in q if j[1]>=t]
            if t<end_slot:
                for k,p in enumerate(self.profiles):
                    if t>=p.offset and (t-p.offset)%p.period==0 and uniform(seed,'arrival',t,k)<p.arrival_probability:
                        queues[k].append((t*self.n+k,t+p.deadline-1));offered[k]+=1
            masks=[]
            for k,q in enumerate(queues):
                mask=0
                for _,deadline in q:
                    remaining=deadline-t+1
                    if remaining>0:mask|=1<<(remaining-1)
                masks.append(mask)
            dist=self.action_probabilities[t%self.period][tuple(masks)]
            u=uniform(seed,'rac_exact_action',t)
            action=next((a for a,cum in enumerate(dist.cumsum()) if u<cum),self.n-1)
            chosen=None;success=False
            if queues[action]:
                chosen=min(queues[action],key=lambda j:(j[1],j[0]));attempts[action]+=1
                success=uniform(seed,'channel',t,0,action)<self.profiles[action].success_probability
                if success:delivered[action]+=1;queues[action].remove(chosen)
            if return_trace:trace.append((t,tuple(masks),action,chosen[0] if chosen else None,success))
        return dict(offered=sum(offered),delivered=sum(delivered),offered_by_arm=offered,
                    delivered_by_arm=delivered,attempts_by_arm=attempts,
                    lp_throughput=self.lp_throughput,targets=self.targets,
                    zero_occupancy_states=self.zero_occupancy_states,
                    action_smoothing=self.action_smoothing,
                    action_trace=trace if return_trace else None)
