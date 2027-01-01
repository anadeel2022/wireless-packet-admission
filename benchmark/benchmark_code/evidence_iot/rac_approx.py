"""RAC-Approx for periodic Bernoulli deadline flows (Deng et al., ToN 2017).

This implementation solves the paper's per-flow occupancy-measure relaxation
(15) with the feasibility LP (P5), then applies its action coupling rule (17)
and (18). It is intentionally limited to a small finite-period model so the
published benchmark can first be validated on its native examples.

Requires scipy for the LP. It is not used by the locked Step 21 experiment.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import lcm
from typing import Sequence

from .environment import uniform


@dataclass(frozen=True)
class Profile:
    offset: int
    period: int
    deadline: int
    arrival_probability: float
    success_probability: float

    def validate(self) -> None:
        if self.offset < 0 or self.period < 1 or self.deadline < 1:
            raise ValueError("offset >= 0, period >= 1 and deadline >= 1 required")
        if not 0.0 < self.arrival_probability <= 1.0:
            raise ValueError("arrival probability must be in (0,1]")
        if not 0.0 < self.success_probability <= 1.0:
            raise ValueError("success probability must be in (0,1]")


def _transition(mask: int, action: int, flow: int, profile: Profile,
                phase: int, n_actions: int) -> dict[int, float]:
    """Transition post-arrival state at phase t to post-arrival at t+1.

    Bit r-1 denotes a packet with r slots (including the current slot) left.
    The action labels are the globally selected flow indices. A non-selected
    local system idles, as in the RAC-Approx construction.
    """
    scheduled = action == flow and mask != 0
    if scheduled:
        # The paper's optimal within-flow packet choice is earliest deadline.
        packet_bit = mask & -mask
        success_mask = mask ^ packet_bit
        failure_mask = mask
        p = profile.success_probability
        next_success = success_mask >> 1
        next_failure = failure_mask >> 1
        probs: dict[int, float] = {}
        probs[next_success] = probs.get(next_success, 0.0) + p
        probs[next_failure] = probs.get(next_failure, 0.0) + (1.0 - p)
    else:
        probs = {mask >> 1: 1.0}

    next_phase = (phase + 1)
    arrival_due = next_phase >= profile.offset and (next_phase - profile.offset) % profile.period == 0
    if not arrival_due:
        return probs
    out: dict[int, float] = {}
    bit = 1 << (profile.deadline - 1)
    b = profile.arrival_probability
    for state, mass in probs.items():
        out[state] = out.get(state, 0.0) + mass * (1.0 - b)
        arrived = state | bit
        out[arrived] = out.get(arrived, 0.0) + mass * b
    return out


class RACApproxPolicy:
    """Solved periodic RAC-Approx policy and rollout for a single radio."""
    def __init__(self, profiles: Sequence[Profile], targets: Sequence[float],
                 *, feasibility_tolerance: float = 1e-8,
                 action_smoothing: float = 1e-6,
                 objective_mode: str = "feasibility"):
        try:
            import numpy as np
            from scipy.optimize import linprog
        except ImportError as exc:  # pragma: no cover - depends on local setup
            raise RuntimeError("RAC-Approx LP requires numpy and scipy") from exc
        self.np = np
        self.profiles = tuple(profiles)
        self.targets = tuple(float(x) for x in targets)
        if not self.profiles or len(self.profiles) != len(self.targets):
            raise ValueError("profiles and targets must have equal positive length")
        for profile in self.profiles:
            profile.validate()
        if any(not 0.0 < q <= 1.0 for q in self.targets):
            raise ValueError("timely-throughput targets must be in (0,1]")
        if not 0.0 <= action_smoothing < 1.0:
            raise ValueError("action_smoothing must be in [0,1)")
        if objective_mode not in ("feasibility", "max_sum"):
            raise ValueError("objective_mode must be 'feasibility' or 'max_sum'")
        self.action_smoothing=float(action_smoothing)
        self.objective_mode=objective_mode
        self.n = len(self.profiles)
        self.period = lcm(*(p.period for p in self.profiles))
        if self.period > 100:
            raise ValueError("period LCM exceeds supported limit (100)")
        # Variables x[t,flow,state,action] = Pr{S_flow(t)=state,A(t)=action}.
        self.states = [range(1 << p.deadline) for p in self.profiles]
        self.index = {}
        self.var_meta = []
        for t in range(self.period):
            for k, p in enumerate(self.profiles):
                for s in self.states[k]:
                    for a in range(self.n):
                        self.index[t, k, s, a] = len(self.var_meta)
                        self.var_meta.append((t, k, s, a))
        nv = len(self.var_meta)
        # Stationary periodic flow conservation for each local MDP state.
        eq_rows=[]; eq_rhs=[]
        for t in range(self.period):
            prev = (t - 1) % self.period
            for k, p in enumerate(self.profiles):
                for s_next in self.states[k]:
                    row = np.zeros(nv)
                    for a in range(self.n):
                        row[self.index[t,k,s_next,a]] += 1.0
                    prev_phase = prev
                    for s in self.states[k]:
                        for a in range(self.n):
                            for dest, prob in _transition(s,a,k,p,prev_phase,self.n).items():
                                if dest == s_next:
                                    row[self.index[prev,k,s,a]] -= prob
                    eq_rows.append(row); eq_rhs.append(0.0)
        # Each arm has unit occupancy each phase.
        for t in range(self.period):
            for k, p in enumerate(self.profiles):
                row=np.zeros(nv)
                for s in self.states[k]:
                    for a in range(self.n): row[self.index[t,k,s,a]]=1.0
                eq_rows.append(row);eq_rhs.append(1.0)
        # Common action-frequency constraints across the parallel systems.
        for t in range(self.period):
            for a in range(self.n-1):
                row=np.zeros(nv)
                for k,p in enumerate(self.profiles):
                    for s in self.states[k]:
                        row[self.index[t,k,s,a]] += 1.0 if k==0 else -1.0
                eq_rows.append(row);eq_rhs.append(0.0)
        ub_rows=[];ub_rhs=[]
        # Throughput in the periodic steady state is at least target q_k.
        for k,p in enumerate(self.profiles):
            row=np.zeros(nv)
            for t in range(self.period):
                for s in self.states[k]:
                    if s:
                        row[self.index[t,k,s,k]] -= p.success_probability / self.period
            ub_rows.append(row);ub_rhs.append(-self.targets[k])
        objective=np.zeros(nv)
        if objective_mode=="max_sum":
            for j,(t,k,s,a) in enumerate(self.var_meta):
                if s and a==k:
                    objective[j]=-self.profiles[k].success_probability/self.period
        # The paper's P5 has a constant feasibility objective. A max-sum
        # alternative is retained for controlled sensitivity, not native runs.
        result=linprog(objective,A_ub=np.asarray(ub_rows),b_ub=np.asarray(ub_rhs),
                       A_eq=np.asarray(eq_rows),b_eq=np.asarray(eq_rhs),
                       bounds=(0,None),method="highs")
        self.lp_status=result.message
        if not result.success:
            raise ValueError(f"RAC-Approx feasibility LP failed: {result.message}")
        if np.max(np.abs(np.asarray(eq_rows)@result.x-np.asarray(eq_rhs)))>feasibility_tolerance:
            raise ArithmeticError("LP equality residual exceeds tolerance")
        x=result.x
        self.action_probabilities=[]
        self.off_support_state_count=0
        for t in range(self.period):
            by_arm=[]
            for k,p in enumerate(self.profiles):
                table={}
                for s in self.states[k]:
                    vals=np.array([x[self.index[t,k,s,a]] for a in range(self.n)])
                    den=float(vals.sum())
                    if den>1e-14:
                        cond=vals/den
                        # Tiny explicit smoothing prevents a zero denominator
                        # in the paper's product coupling for off-support joint
                        # states. Report it as a finite-precision extension.
                        table[s]=(1.0-self.action_smoothing)*cond+self.action_smoothing/self.n
                    else:
                        # The paper's conditional probability is undefined at
                        # zero-occupancy states. Record and use uniform action
                        # probabilities as an explicit off-support extension.
                        table[s]=np.full(self.n,1/self.n)
                        self.off_support_state_count+=1
                by_arm.append(table)
            self.action_probabilities.append(by_arm)
        self.lp_throughput=tuple(
            sum(self.profiles[k].success_probability*x[self.index[t,k,s,k]]
                for t in range(self.period) for s in self.states[k] if s)/self.period
            for k in range(self.n))

    def action_distribution(self, phase: int, queue_masks: Sequence[int]):
        """Apply RAC-Approx product coupling (18) to current per-flow states."""
        if len(queue_masks)!=self.n: raise ValueError("one queue mask per profile required")
        probs=self.np.ones(self.n)
        for k,mask in enumerate(queue_masks):
            probs *= self.action_probabilities[phase%self.period][k][int(mask)]
        z=float(probs.sum())
        if z<=0 or not self.np.isfinite(z):
            raise ArithmeticError("RAC-Approx product coupling is undefined")
        return probs/z

    def simulate(self, seed: int, slots: int, *, return_trace: bool=False):
        """Run finite-horizon periodic-i.i.d. traffic with a complete drain."""
        if slots<1: raise ValueError("slots must be positive")
        queues=[[] for _ in self.profiles]  # (packet_id,deadline_slot)
        offered=[0]*self.n; delivered=[0]*self.n; attempts=[0]*self.n
        trace=[];fallback_count=0
        drain=max(p.deadline for p in self.profiles)-1
        for t in range(slots+drain):
            for q in queues:
                q[:] = [job for job in q if job[1]>=t]
            if t<slots:
                for k,p in enumerate(self.profiles):
                    if t>=p.offset and (t-p.offset)%p.period==0 and uniform(seed,"arrival",t,k)<p.arrival_probability:
                        queues[k].append((t*self.n+k,t+p.deadline-1));offered[k]+=1
            masks=[]
            for k,p in enumerate(self.profiles):
                mask=0
                for _,deadline in queues[k]:
                    remaining=deadline-t+1
                    if remaining>0: mask |= 1<<(remaining-1)
                masks.append(mask)
            dist=self.action_distribution(t,masks)
            u=uniform(seed,"rac_approx_action",t)
            action=next((a for a,cum in enumerate(dist.cumsum()) if u<cum),self.n-1)
            chosen=None;success=False
            if queues[action]:
                chosen=min(queues[action],key=lambda job:(job[1],job[0]))
                attempts[action]+=1
                success=uniform(seed,"channel",t,0,action)<self.profiles[action].success_probability
                if success:
                    delivered[action]+=1;queues[action].remove(chosen)
            if return_trace: trace.append((t,action,chosen[0] if chosen else None,success))
        return dict(offered=sum(offered),delivered=sum(delivered),offered_by_arm=offered,
                    delivered_by_arm=delivered,attempts_by_arm=attempts,
                    lp_throughput=self.lp_throughput,targets=self.targets,
                    coupling_fallbacks=fallback_count,
                    action_smoothing=self.action_smoothing,
                    objective_mode=self.objective_mode,
                    zero_occupancy_local_states=self.off_support_state_count,
                    action_trace=trace if return_trace else None)
