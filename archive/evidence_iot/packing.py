"""Exact feasibility of slot reservations via integral maximum flow."""
from collections import deque
from itertools import combinations


def reserve(jobs, start, capacity, devices=None):
    """jobs: (id, absolute_deadline, remaining_attempts).

    All jobs have already arrived. At most one attempt per packet per slot.
    If devices maps packet IDs to device IDs, enforce one attempt per device
    per slot in addition to the per-packet constraint.
    Returns a complete feasible plan or None, without changing the input.
    This is a feasibility solver, not an optimal stochastic scheduler.
    """
    jobs = tuple(jobs)
    if capacity < 1:
        raise ValueError('capacity must be positive')
    if len({j[0] for j in jobs}) != len(jobs):
        raise ValueError('job identifiers must be unique')
    if any(k <= 0 for _, _, k in jobs):
        raise ValueError('remaining attempts must be positive')
    if not jobs:
        return {}
    end = max(d for _, d, _ in jobs)
    if any(d < start or k > d - start + 1 for _, d, k in jobs):
        return None
    source, sink = ('source',), ('sink',)
    adj, residual = {}, {}
    def edge(u, v, c):
        adj.setdefault(u, []).append(v)
        adj.setdefault(v, []).append(u)
        residual[u, v] = c
        residual[v, u] = 0
    device_slots = set()
    for jid, deadline, required in jobs:
        node = ('job', jid)
        edge(source, node, required)
        for t in range(start, deadline + 1):
            if devices is None:
                edge(node, ('slot', t), 1)
            else:
                ds = ('device_slot', devices[jid], t)
                edge(node, ds, 1)
                device_slots.add(ds)
    for ds in sorted(device_slots, key=repr):
        edge(ds, ('slot', ds[2]), 1)
    for t in range(start, end + 1):
        edge(('slot', t), sink, capacity)
    required_flow = sum(k for _, _, k in jobs)
    flow = 0
    while flow < required_flow:
        parent = {source: None}
        queue = deque([source])
        while queue and sink not in parent:
            u = queue.popleft()
            for v in adj[u]:
                if v not in parent and residual[u, v] > 0:
                    parent[v] = u
                    queue.append(v)
        if sink not in parent:
            return None
        v, amount = sink, required_flow
        while parent[v] is not None:
            u = parent[v]
            amount = min(amount, residual[u, v])
            v = u
        v = sink
        while parent[v] is not None:
            u = parent[v]
            residual[u, v] -= amount
            residual[v, u] += amount
            v = u
        flow += amount
    return {jid: tuple(t for t in range(start, deadline + 1)
                       if residual[(('slot', t) if devices is None else
                                    ('device_slot', devices[jid], t)), ('job', jid)] == 1)
            for jid, deadline, _ in jobs}


def optimal_batch(jobs, start, capacity):
    """Exact admitted-weight optimum for <=12 simultaneous known jobs.

    jobs=(id, deadline, required_attempts, weight); no future arrivals known.
    """
    if len(jobs) > 12:
        raise ValueError('Exact subset benchmark is restricted to 12 jobs')
    best_weight, best_ids, best_plan = 0.0, (), {}
    for count in range(1, len(jobs) + 1):
        for subset in combinations(jobs, count):
            weight = sum(j[3] for j in subset)
            if weight <= best_weight:
                continue
            plan = reserve([j[:3] for j in subset], start, capacity)
            if plan is not None:
                best_weight, best_ids, best_plan = weight, tuple(j[0] for j in subset), plan
    return {'weight': best_weight, 'admitted_ids': best_ids, 'plan': best_plan}
