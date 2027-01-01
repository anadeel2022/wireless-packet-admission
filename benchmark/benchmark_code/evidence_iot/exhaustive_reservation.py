"""Independent slot-assignment feasibility oracle for tiny single-radio jobs.

Uses direct depth-first combinations; does not call the max-flow primitive.
Computationally restricted to short deadlines and a handful of jobs.
"""
from itertools import combinations


def exhaustive_reserve(jobs,start,capacity,devices=None):
    jobs=tuple(jobs)
    if capacity!=1:raise ValueError('Independent oracle restricted to capacity one')
    if len(jobs)>6 or (jobs and max(d for _,d,_ in jobs)-start>3):
        raise ValueError('Independent oracle restricted to <=6 jobs, span <=4 slots')
    if len({jid for jid,_,_ in jobs})!=len(jobs):raise ValueError('Duplicate packet identifier')
    if any(k<=0 for _,_,k in jobs):raise ValueError('Nonpositive retry count')
    if not jobs:return {}
    if any(d<start or k>d-start+1 for _,d,k in jobs):return None
    # Smallest domain first speeds search. The search is unrelated to flow paths.
    ordered=sorted(jobs,key=lambda j:(j[1]-start+1-j[2],j[1],j[0]))
    used=set();selected={}
    def search(index):
        if index==len(ordered):return True
        jid,deadline,k=ordered[index]
        for slots in combinations(range(start,deadline+1),k):
            if used.isdisjoint(slots):
                used.update(slots);selected[jid]=slots
                if search(index+1):return True
                del selected[jid];used.difference_update(slots)
        return False
    return selected.copy() if search(0) else None
