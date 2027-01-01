"""Deng et al. (ToN 2017) lead-time normalized largest-deficit-first.

Native A&E profile: offset, period, deadline, Bernoulli opportunity, known p.
The causal deficit update is made after each transmission outcome.
"""
from .environment import uniform


def simulate_lldf_profiles(profiles,seed,targets,slots,start=0,timing="prior",return_trace=False):
    if timing not in ("prior","pre_credit"):raise ValueError("Unknown deficit timing")
    profiles=tuple(profiles)
    if not profiles or len(profiles)!=len(targets) or not isinstance(slots,int) or slots<1:
        raise ValueError('Invalid profiles, targets or horizon')
    if not isinstance(start,int) or not 0<=start<=slots:raise ValueError('Invalid service start')
    for offset,period,deadline,arrival,p in profiles:
        if not all(isinstance(x,int) for x in (offset,period,deadline)) or offset<0 or period<1 or deadline<1:
            raise ValueError('Invalid A&E times')
        if not 0<=arrival<=1 or not 0<p<1:raise ValueError('Invalid probability')
    if any(not 0<q<=1 for q in targets):raise ValueError('Invalid timely target')
    arms=len(profiles);queue=[];deficit=[0.]*arms
    offered=[0]*arms;delivered=[0]*arms;attempts=[0]*arms;trace=[] if return_trace else None
    for t in range(start,slots+max(x[2] for x in profiles)-1):
        queue=[job for job in queue if job[2]>=t]
        if t<slots:
            for arm,(offset,period,deadline,arrival,p) in enumerate(profiles):
                if t>=offset and (t-offset)%period==0 and uniform(seed,'arrival',t,arm)<arrival:
                    queue.append((t*arms+arm,arm,t+deadline-1));offered[arm]+=1
        chosen=None;success=False
        candidates={i for _,i,_ in queue}
        if candidates:
            lead={i:min(deadline-t+1 for _,arm,deadline in queue if arm==i) for i in candidates}
            arm=max(candidates,key=lambda i:((deficit[i]+(targets[i] if timing=="pre_credit" else 0.))*profiles[i][4]/lead[i],-i))
            chosen=min((job for job in queue if job[1]==arm),key=lambda job:(job[2],job[0]))
            attempts[arm]+=1
            success=uniform(seed,'channel',t,0,arm)<profiles[arm][4]
            if success:delivered[arm]+=1;queue.remove(chosen)
        if return_trace:trace.append((t,None if chosen is None else chosen[1],None if chosen is None else chosen[0],success))
        for i,q in enumerate(targets):
            deficit[i]=max(0.,deficit[i]-int(success and chosen[1]==i))+q
    result=dict(offered=sum(offered),delivered=sum(delivered),offered_by_arm=offered,
                delivered_by_arm=delivered,attempts_by_arm=attempts,final_deficit=deficit,timing=timing)
    if return_trace:result["decision_trace"]=trace
    return result


def simulate_lldf(config,seed,targets,start=None):
    config.validate()
    if config.capacity!=1 or not config.single_radio or config.channel_mode!='stationary' or config.arrival_mode!='bernoulli':
        raise ValueError('L-LDF mapping requires single-radio stationary Bernoulli model')
    arms=len(config.probabilities)
    rates=config.arrival_rates or (config.arrival_probability,)*arms
    start=config.production_training_slots if start is None else start
    profiles=tuple((start,1,config.deadline_for(i),rates[i],config.probabilities[i]) for i in range(arms))
    return simulate_lldf_profiles(profiles,seed,targets,config.slots,start)
