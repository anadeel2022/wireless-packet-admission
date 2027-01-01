"""Exact short-block dynamic program for the restricted reservation policy.

The block value is computed exactly for a fixed retry-gate vector. The outer
sum integrates over the binomial training outcomes and the empty-start events.
The dynamic program is intentionally restricted to one radio, Bernoulli
arrivals, and small deadlines/blocks. It is not a general scalable solver.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
from math import comb

from .packing import reserve
from .statistics import beta_mixture_lower, retry_budget


def _training_observation_counts(devices: int, startup: int, forced: int):
    counts = [0] * devices
    for t in range(-startup, 0):
        counts[(t + startup) % devices] += 1
    for t in range(forced):
        counts[t % devices] += 1
    return tuple(counts)


def gate_distribution(probabilities, deadlines, epsilons, delta, startup, forced):
    """Exact probability mass over frozen K vectors for alternating training."""
    m = len(probabilities)
    if not (len(deadlines) == len(epsilons) == m):
        raise ValueError("Per-device arrays must have equal lengths")
    n_by_device = _training_observation_counts(m, startup, forced)
    alpha = delta / m
    result = defaultdict(float)
    for successes in _product_ranges(tuple(n + 1 for n in n_by_device)):
        mass = 1.0
        gates = []
        for i, s in enumerate(successes):
            n = n_by_device[i]
            p = probabilities[i]
            mass *= comb(n, s) * p**s * (1-p)**(n-s)
            lower = beta_mixture_lower(s, n, delta, m)
            gates.append(retry_budget(lower, epsilons[i], deadlines[i]))
        result[tuple(gates)] += mass
    total = sum(result.values())
    if abs(total - 1.0) > 1e-10:
        raise ArithmeticError(f"Training gate probabilities sum to {total}")
    return dict(result)


def _product_ranges(sizes):
    if not sizes:
        yield ()
        return
    def visit(prefix, j):
        if j == len(sizes):
            yield tuple(prefix)
            return
        for value in range(sizes[j]):
            prefix.append(value)
            yield from visit(prefix, j + 1)
            prefix.pop()
    yield from visit([], 0)


def exact_empty_start_value(gates, arrival_rates, probabilities, deadlines,
                             block_length, start_offset=0, radio_start=10,
                             max_block=12):
    """Expected timely deliveries from arrivals in one block, by exact DP.

    Jobs are represented by (id, device, absolute_deadline, remaining_attempts).
    The deterministic reservation solver and admission order match the main
    capacity-one simulation. Arrivals stop at the block boundary, then jobs
    receive a complete deadline drain.
    """
    m = len(gates)
    if not (len(arrival_rates) == len(probabilities) == len(deadlines) == m):
        raise ValueError("Per-device arrays must have equal lengths")
    if m > 2 or max(deadlines) > 3 or block_length > max_block:
        raise ValueError("Exact block DP is restricted to <=2 devices, d<=3, ell<=12")
    if block_length < 1 or start_offset < 0:
        raise ValueError("Invalid block interval")
    if any(k is not None and not 1 <= k <= deadlines[i] for i, k in enumerate(gates)):
        raise ValueError("Retry gate exceeds device deadline")

    block_start = radio_start + start_offset
    block_end = block_start + block_length
    stop = block_end + max(deadlines) - 1
    # State probabilities immediately before arrivals at the current slot.
    states = {(): 1.0}
    expected_deliveries = 0.0

    for t in range(block_start, stop):
        next_states = defaultdict(float)
        for state, state_mass in states.items():
            patterns = _arrival_patterns(state, t, block_end, arrival_rates,
                                         gates, deadlines, m)

            for after_arrivals, arrival_mass in patterns:
                plan = reserve([(j, d, rem) for j, _, d, rem in after_arrivals], t, 1,
                               {j: arm for j, arm, _, _ in after_arrivals}) if after_arrivals else {}
                scheduled = [j for j, slots in plan.items() if t in slots]
                if len(scheduled) > 1:
                    raise AssertionError("Single-radio plan scheduled multiple jobs")
                if not scheduled:
                    next_states[after_arrivals] += state_mass * arrival_mass
                    continue
                jid = scheduled[0]
                arm = next(item[1] for item in after_arrivals if item[0] == jid)
                p = probabilities[arm]
                mass = state_mass * arrival_mass
                for success, outcome_mass in ((True, p), (False, 1.0-p)):
                    updated = []
                    reward = 0
                    for old_j, old_arm, deadline, remaining in after_arrivals:
                        if old_j != jid:
                            updated.append((old_j, old_arm, deadline, remaining))
                        elif success:
                            reward = 1
                        elif remaining > 1:
                            updated.append((old_j, old_arm, deadline, remaining - 1))
                    if reward:
                        expected_deliveries += mass * outcome_mass
                    if any(deadline <= t for _, _, deadline, _ in updated):
                        raise AssertionError("Reservation plan left an expired retry obligation")
                    next_states[tuple(sorted(updated))] += mass * outcome_mass
        states = dict(next_states)
    if any(state for state in states):
        raise AssertionError("Deadline drain left unresolved packets")
    return expected_deliveries


def _arrival_patterns(state, t, block_end, arrival_rates, gates, deadlines, m):
    """Joint Bernoulli arrivals with the simulator's rotating admission order."""
    if t >= block_end:
        return [(state, 1.0)]
    # Process each joint arrival mask in the exact rotating order.
    grouped = defaultdict(float)
    for mask in range(1 << m):
        mass = 1.0
        for i, lam in enumerate(arrival_rates):
            mass *= lam if (mask >> i) & 1 else (1-lam)
        if not mass:
            continue
        st = state
        for i in sorted((i for i in range(m) if (mask >> i) & 1),
                        key=lambda i: (i-t) % m):
            st = _admit(st, t, i, gates, deadlines, m)
        grouped[st] += mass
    return list(grouped.items())


def _admit(state, t, i, gates, deadlines, m):
    k = gates[i]
    if k is None:
        return state
    jid = t * m + i
    deadline = t + deadlines[i] - 1
    candidate = tuple(sorted(state + ((jid, i, deadline, k),)))
    jobs = [(j, d, rem) for j, _, d, rem in candidate]
    device_map = {j: arm for j, arm, _, _ in candidate}
    return candidate if reserve(jobs, t, 1, device_map) is not None else state


def exact_block_lower_bound(probabilities, arrival_rates, deadlines, epsilons,
                            horizon=120, block_length=12, delta=.05,
                            startup=6, forced=10, radio_start=10):
    """Compute the exact restricted block lower bound and its components."""
    if horizon < 1 or block_length < 1:
        raise ValueError("Horizon and block length must be positive")
    gates = gate_distribution(probabilities, deadlines, epsilons, delta,
                              startup, forced)
    rows = []
    total = 0.0
    m = len(probabilities)
    for start in range(0, horizon, block_length):
        ell = min(block_length, horizon-start)
        for gate, gate_mass in gates.items():
            empty_prob = 1.0
            for i, k in enumerate(gate):
                if k is not None:
                    empty_prob *= (1-arrival_rates[i]) ** min(deadlines[i]-1, start)
            value = exact_empty_start_value(gate, arrival_rates, probabilities,
                                            deadlines, ell, start,
                                            radio_start=radio_start,
                                            max_block=block_length)
            term = gate_mass * empty_prob * value
            total += term
            rows.append({"block_start":start,"block_length":ell,"gates":gate,
                         "gate_probability":gate_mass,"empty_start_probability":empty_prob,
                         "empty_start_expected_deliveries":value,"lower_bound_term":term})
    return {"lower_bound":total,"gate_distribution":gates,"components":rows,
            "scope":"exact restricted DP for <=2 devices, deadline<=3, blocks<=12"}


def exact_short_horizon_expectation(probabilities, arrival_rates, deadlines,
                                    epsilons, horizon=8, delta=.05,
                                    startup=6, forced=10, radio_start=10):
    """Exact reference expectation for unit tests on horizons <= 12."""
    if horizon > 12:
        raise ValueError("Exact reference check is limited to horizons <=12")
    gates = gate_distribution(probabilities, deadlines, epsilons, delta,
                              startup, forced)
    return sum(mass * exact_empty_start_value(
        gate, arrival_rates, probabilities, deadlines, horizon, 0,
        radio_start=radio_start, max_block=12)
        for gate, mass in gates.items())


def exact_horizon_expectation(probabilities, arrival_rates, deadlines,
                              epsilons, horizon=120, delta=.05,
                              startup=6, forced=10, radio_start=10):
    """Exact whole-horizon expectation for the restricted finite-state model.

    This dynamic program provides the reference denominator for the reported
    block-bound ratios. It is restricted to <=2 devices and deadlines <=3.
    """
    if horizon < 1:
        raise ValueError("Horizon must be positive")
    gates = gate_distribution(probabilities, deadlines, epsilons, delta,
                              startup, forced)
    return sum(mass * exact_empty_start_value(
        gate, arrival_rates, probabilities, deadlines, horizon, 0,
        radio_start=radio_start, max_block=horizon)
        for gate, mass in gates.items())
