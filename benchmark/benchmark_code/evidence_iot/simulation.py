"""Stationary ACK-only simulation. Policies never receive latent outcomes."""
from dataclasses import dataclass
from .statistics import retry_budget, hoeffding_lower, beta_mixture_lower, beta_certifies
from .packing import reserve
from .exhaustive_reservation import exhaustive_reserve
from .environment import Environment, uniform

FROZEN_POLICIES = ('cs_beta_train_freeze', 'plugin_train_freeze', 'cs_hoeffding_train_freeze', 'cs_beta_train_freeze_edf', 'cs_beta_train_freeze_oracle_edf')
POLICIES = ('known_p', 'plugin', 'fixed_margin', 'cs_hoeffding',
            'cs_beta', 'cs_beta_idle', 'cs_beta_uniform',
            'cs_beta_balanced', 'cs_beta_threshold', 'cs_beta_balanced_certify', 'cs_beta_threshold_certify', 'cs_beta_train_freeze', 'plugin_train_freeze', 'cs_hoeffding_train_freeze', 'cs_beta_train_freeze_edf', 'cs_beta_train_freeze_oracle_edf')


@dataclass(frozen=True)
class Config:
    probabilities: tuple = (.72, .85)
    slots: int = 600
    capacity: int = 1
    arrival_probability: float = .20
    deadline: int = 5
    epsilon: float = .10
    delta: float = .05
    training_slots: int = 100
    production_training_slots: int = 0
    margin: float = .10
    device_deadlines: tuple = ()
    device_epsilons: tuple = ()
    arrival_rates: tuple = ()
    training_budget: int | None = None
    single_radio: bool = False
    admission_order: str = 'fixed'
    arrival_mode: str = 'bernoulli'
    burst_switch_probability: float = .05
    channel_mode: str = 'stationary'
    shift_fraction: float = .5
    drop_size: float = .20

    def deadline_for(self, arm):
        return self.device_deadlines[arm] if self.device_deadlines else self.deadline

    def epsilon_for(self, arm):
        return self.device_epsilons[arm] if self.device_epsilons else self.epsilon

    def validate(self):
        if not self.probabilities or any(not 0 < p < 1 for p in self.probabilities):
            raise ValueError('Link probabilities must lie strictly between 0 and 1')
        if not isinstance(self.production_training_slots,int) or not 0<=self.production_training_slots<=self.slots:
            raise ValueError('Invalid production training duration')
        if self.slots < 1 or self.capacity < 1 or self.deadline < 1 or self.training_slots < 0:
            raise ValueError('Invalid slot, capacity, deadline or training count')
        if not 0 <= self.arrival_probability <= 1:
            raise ValueError('arrival probability must lie in [0,1]')
        if not 0 < self.epsilon < 1 or not 0 < self.delta < 1 or not 0 <= self.margin < 1:
            raise ValueError('Invalid epsilon, delta or margin')
        for name in ('device_deadlines', 'device_epsilons', 'arrival_rates'):
            value = getattr(self, name)
            if value and len(value) != len(self.probabilities):
                raise ValueError(name + ' must have one entry per device')
        if any(not isinstance(d, int) or d < 1 for d in self.device_deadlines):
            raise ValueError('Device deadlines must be positive integers')
        if any(not 0 < e < 1 for e in self.device_epsilons):
            raise ValueError('Device epsilon must lie in (0,1)')
        if any(not 0 <= r <= 1 for r in self.arrival_rates):
            raise ValueError('Device arrival rates must lie in [0,1]')
        if self.training_budget is not None and self.training_budget < self.training_slots * self.capacity:
            raise ValueError('Training budget must cover startup attempts')
        if self.admission_order not in ('fixed', 'rotate', 'deadline'):
            raise ValueError('Unknown admission order')
        if self.arrival_mode not in ('bernoulli', 'bursty') or self.channel_mode not in ('stationary', 'drop'):
            raise ValueError('Unknown environment mode')
        if not 0 < self.burst_switch_probability < 1 or not 0 < self.shift_fraction < 1 or not 0 <= self.drop_size < 1:
            raise ValueError('Invalid burst or channel-drop parameter')


class Estimate:
    def __init__(self, policy, arms, delta, margin):
        self.policy, self.arms, self.delta, self.margin = policy, arms, delta, margin
        self.samples, self.successes = [0] * arms, [0] * arms
        self.cache = {}

    def observe(self, arm, success):
        self.samples[arm] += 1
        self.successes[arm] += int(success)

    def lower(self, arm):
        n, s = self.samples[arm], self.successes[arm]
        key = arm, n, s
        if key in self.cache:
            return self.cache[key]
        if self.policy in ('cs_hoeffding', 'cs_hoeffding_train_freeze'):
            result = hoeffding_lower(s, n, self.delta, self.arms)
        elif self.policy.startswith('cs_beta'):
            result = beta_mixture_lower(s, n, self.delta, self.arms)
        else:
            result = s / n if n else 0.0
            if self.policy == 'fixed_margin':
                result = max(0, result - self.margin)
        self.cache[key] = result
        return result


def simulate(config, policy, seed, audit=False, horizon_checkpoints=None):
    config.validate()
    checkpoints=set(horizon_checkpoints or [])
    if any(not isinstance(t,int) or not 0<=t<=config.slots for t in checkpoints):
        raise ValueError('Checkpoints must be integer production boundaries in [0,slots]')
    horizon_rows=[]
    if policy not in POLICIES:
        raise ValueError('Unknown policy')
    if policy in FROZEN_POLICIES:
        if config.capacity!=1 or not config.single_radio or config.channel_mode!='stationary' or config.arrival_mode!='bernoulli':
            raise ValueError('Train-freeze requires stationary Bernoulli capacity-one single-radio model')
        if config.training_budget is not None and config.training_slots+config.production_training_slots>config.training_budget:
            raise ValueError('Train-freeze budget exceeded')
    arms = len(config.probabilities)
    environment = Environment(config, seed)
    estimates = Estimate(policy, arms, config.delta, config.margin)
    data_attempts = training_attempts = deliveries = admitted = offered = 0
    evidence_rejections = capacity_rejections = 0
    invalid_admission_bounds = unmet_analytical_targets = 0
    reservation_sum = 0
    packets, active, records = {}, {}, []
    first_certification = [None] * arms
    training_by_arm = [0] * arms
    online_training_on_certifiable = 0
    audit_events = []
    first_miscoverage = [None] * arms
    previous_miscoverage = [False] * arms
    miscovered_updates = [0] * arms
    observation_index = 0
    service_acks_excluded_from_inference = 0
    forced_training_rejections = 0
    idle_opportunities = 0
    offered_by_arm = [0] * arms
    uncertified_slots_before_first = [0] * arms
    def observe(arm, outcome, t, phase):
        nonlocal observation_index,service_acks_excluded_from_inference
        observation_index += 1
        if policy in FROZEN_POLICIES and phase=='service':
            service_acks_excluded_from_inference += 1
            return
        estimates.observe(arm, outcome)
        if audit and policy.startswith('cs_') and config.channel_mode == 'stationary':
            lower = estimates.lower(arm)
            true_p = environment.true_probability(arm, t)
            bad = lower > true_p + 1e-12
            miscovered_updates[arm] += int(bad)
            if bad != previous_miscoverage[arm]:
                event = {'arm':arm, 'slot':t, 'phase':phase,
                         'observation_index':observation_index,
                         'device_samples':estimates.samples[arm],
                         'successes':estimates.successes[arm],
                         'lower':lower, 'true_probability':true_p,
                         'event':'enter_miscoverage' if bad else 'exit_miscoverage'}
                audit_events.append(event)
                if bad and first_miscoverage[arm] is None:
                    first_miscoverage[arm] = event.copy()
            previous_miscoverage[arm] = bad
        if not policy.startswith('cs_') or first_certification[arm] is not None:
            return
        threshold = 1-config.epsilon_for(arm)**(1/config.deadline_for(arm))
        n,s = estimates.samples[arm],estimates.successes[arm]
        crossed = (hoeffding_lower(s,n,config.delta,arms) >= threshold
                   if policy in ('cs_hoeffding','cs_hoeffding_train_freeze') else beta_certifies(s,n,threshold,config.delta,arms))
        if crossed:
            first_certification[arm] = {'slot':t, 'samples':n, 'phase':phase, 'idle_opportunities':idle_opportunities, 'offered_before_first':offered_by_arm[arm]}
    deadline_max = max(config.deadline_for(i) for i in range(arms))
    def pack(jobs, t):
        device_map = {j: packets[j][0] for j, _, _ in jobs} if config.single_radio else None
        if policy=='cs_beta_train_freeze_oracle_edf':
            return exhaustive_reserve(jobs,t,config.capacity,device_map)
        return reserve(jobs, t, config.capacity, device_map)
    for t in range(-config.training_slots, 0):
        for resource in range(config.capacity):
            arm = ((t + config.training_slots) * config.capacity + resource) % arms
            outcome = environment.attempt(arm, t, resource)
            observe(arm, outcome, t, 'startup')
            training_by_arm[arm] += 1
            training_attempts += 1
    startup_samples = estimates.samples.copy()
    # Production is followed by a complete deadline drain. No censored packets.
    end = config.slots + deadline_max - 1
    def snapshot(boundary):
        for i in range(arms):
            first=first_certification[i]
            horizon_rows.append({'boundary':boundary,'arm':i,
                'certificate_before_boundary':bool(first),
                'restricted_observations':first['samples'] if first else estimates.samples[i],
                'startup_observations':startup_samples[i],
                'idle_opportunities_elapsed':idle_opportunities,
                'total_training_elapsed':training_attempts,
                'training_by_device_elapsed':training_by_arm[i],
                'arrivals_before_first_or_boundary':first['offered_before_first'] if first else offered_by_arm[i]})
    def verify_prefix(now):
        work=0
        for due,remaining in sorted((packets[j][2],a['remaining']) for j,a in active.items()):
            work+=remaining
            assert remaining>0 and work<=due-now+1
    for t in range(end):
        if t in checkpoints:
            snapshot(t)
        if t < config.slots:
            for i in range(arms):
                uncertified_slots_before_first[i] += int(first_certification[i] is None)
            arrivals = environment.arrivals(t)
            if config.admission_order == 'rotate':
                arrivals.sort(key=lambda i: (i-t) % arms)
            elif config.admission_order == 'deadline':
                arrivals.sort(key=lambda i: (config.deadline_for(i), (i-t) % arms))
            for arm in arrivals:
                jid = t * arms + arm
                offered += 1
                offered_by_arm[arm] += 1
                deadline, epsilon = config.deadline_for(arm), config.epsilon_for(arm)
                packets[jid] = (arm, t, t + deadline - 1)
                lower = environment.true_probability(arm, t) if policy == 'known_p' else estimates.lower(arm)
                forced_training = policy in FROZEN_POLICIES and t<config.production_training_slots
                if forced_training:
                    lower=0.0
                    forced_training_rejections+=1
                k = retry_budget(lower, epsilon, deadline)
                if k is None:
                    evidence_rejections += 1
                    physical_k = (retry_budget(config.probabilities[arm],epsilon,deadline)
                                  if config.channel_mode == 'stationary' else None)
                    # Evaluator-only attribution; true parameters never alter decisions.
                    cause = ('physical_infeasibility' if physical_k is None else 'insufficient_evidence') if config.channel_mode == 'stationary' else 'unclassified_nonstationary'
                    records.append({'packet': jid, 'arm': arm, 'arrival': t,
                                    'status': 'rejected_evidence', 'lower': lower, 'rejection_cause':cause, 'forced_training':forced_training})
                    continue
                jobs = [(j, packets[j][2], a['remaining']) for j, a in active.items()]
                plan = pack(jobs + [(jid, packets[jid][2], k)], t)
                if plan is None:
                    capacity_rejections += 1
                    records.append({'packet': jid, 'arm': arm, 'arrival': t,
                                    'status': 'rejected_capacity', 'lower': lower})
                    continue
                admitted += 1
                reservation_sum += k
                invalid_admission_bounds += int(lower > environment.true_probability(arm, t) + 1e-12)
                actual_risk = ((1 - config.probabilities[arm]) ** k
                               if config.channel_mode == 'stationary' else None)
                if actual_risk is not None:
                    unmet_analytical_targets += int(actual_risk > epsilon + 1e-12)
                row = {'packet': jid, 'arm': arm, 'arrival': t, 'deadline': packets[jid][2],
                       'status': 'pending', 'lower': lower, 'reserved': k, 'attempts': 0, 'epsilon': epsilon,
                       'analytical_failure_probability': actual_risk,
                       'samples_at_admission': estimates.samples[arm],
                       'observation_index_at_admission': observation_index,
                       'true_probability_at_admission': environment.true_probability(arm,t)}
                records.append(row)
                active[jid] = {'remaining': k, 'row': row}
                verify_prefix(t)
            if policy in FROZEN_POLICIES: verify_prefix(t)
        plan = pack([(j, packets[j][2], a['remaining']) for j, a in active.items()], t)
        if plan is None:
            raise AssertionError('Previously admitted reservations became infeasible')
        scheduled = sorted(j for j, slots in plan.items() if t in slots)
        if policy in ('cs_beta_train_freeze_edf','cs_beta_train_freeze_oracle_edf') and active:
            # Feasible preemptive single-radio EDF service with the same admission gate.
            scheduled = [min(active, key=lambda j: (packets[j][2], packets[j][1], j))]
        if len(scheduled) > config.capacity or len(set(scheduled)) != len(scheduled):
            raise AssertionError('Resource or per-packet constraint violated')
        if config.single_radio and len({packets[j][0] for j in scheduled}) != len(scheduled):
            raise AssertionError('Single-radio constraint violated')
        occupied_arms = {packets[j][0] for j in scheduled}
        for resource, jid in enumerate(scheduled):
            arm = packets[jid][0]
            outcome = environment.attempt(arm, t, resource)
            observe(arm, outcome, t, 'service')
            data_attempts += 1
            state = active[jid]
            assert t <= packets[jid][2] and 1 <= state["remaining"] <= state["row"]["reserved"]
            state['remaining'] -= 1
            state['row']['attempts'] += 1
            if outcome:
                deliveries += 1
                state['row']['status'] = 'delivered'
                state['row']['completion'] = t
                del active[jid]
            elif state['remaining'] == 0:
                state['row']['status'] = 'failed_budget'
                del active[jid]
        verify_prefix(t+1)
        if t < config.slots:
            idle_opportunities += config.capacity-len(scheduled)
        if policy in FROZEN_POLICIES and t<config.production_training_slots:
            if scheduled:raise AssertionError('Service during fixed production training')
            arm=t%arms
            observe(arm,environment.attempt(arm,t,0),t,'production_training')
            training_by_arm[arm]+=1
            training_attempts+=1
        # Only this explicit policy gathers additional samples in free resources.
        # Every such training transmission is priced in the reported resource use.
        if policy in ('cs_beta_idle', 'cs_beta_uniform', 'cs_beta_balanced', 'cs_beta_threshold', 'cs_beta_balanced_certify', 'cs_beta_threshold_certify') and t < config.slots:
            for resource in range(len(scheduled), config.capacity):
                if config.training_budget is not None and training_attempts >= config.training_budget:
                    break
                candidates = [i for i in range(arms) if not config.single_radio or i not in occupied_arms]
                if policy.endswith('_certify'):
                    candidates = [i for i in candidates if retry_budget(estimates.lower(i), config.epsilon_for(i), config.deadline_for(i)) is None]
                if not candidates:
                    break
                if policy == 'cs_beta_uniform':
                    arm = candidates[min(int(uniform(seed, 'train_selection', t, resource) * len(candidates)), len(candidates)-1)]
                elif policy in ('cs_beta_threshold', 'cs_beta_threshold_certify'):
                    def priority(i):
                        n = estimates.samples[i]
                        empirical = estimates.successes[i] / n if n else .5
                        d, e = config.deadline_for(i), config.epsilon_for(i)
                        lower_k = retry_budget(estimates.lower(i), e, d)
                        empirical_k = retry_budget(empirical, e, d)
                        gap = (lower_k or d+1) - (empirical_k or d+1)
                        rate = config.arrival_rates[i] if config.arrival_rates else config.arrival_probability
                        return rate * (1 + max(0, gap)) / (n+1)**.5
                    arm = max(candidates, key=lambda i: (priority(i), -i))
                else:
                    arm = min(candidates, key=lambda i: (estimates.samples[i], i))
                occupied_arms.add(arm)
                outcome = environment.attempt(arm, t, resource)
                online_training_on_certifiable += int(retry_budget(estimates.lower(arm), config.epsilon_for(arm), config.deadline_for(arm)) is not None)
                observe(arm, outcome, t, 'online_training')
                training_by_arm[arm] += 1
                training_attempts += 1
    if config.slots==end and config.slots in checkpoints:
        snapshot(config.slots)
    if active:
        raise AssertionError('Drain left unresolved admitted packets')
    assert all(q["attempts"]==q["reserved"] for q in records if q["status"]=="failed_budget")
    failed = admitted - deliveries
    total_opportunities = (config.training_slots + end) * config.capacity
    classes = []
    for arm in range(arms):
        arm_records = [r for r in records if r['arm'] == arm]
        arm_admitted = [r for r in arm_records if r['status'] in ('delivered', 'failed_budget')]
        successes = sum(r['status'] == 'delivered' for r in arm_records)
        first=first_certification[arm]
        classes.append({'arm': arm, 'deadline': config.deadline_for(arm),
                        'epsilon': config.epsilon_for(arm), 'offered': len(arm_records),
                        'admitted': len(arm_admitted), 'delivered': successes,
                        'failed': len(arm_admitted)-successes,
                        'physical_infeasibility_rejections':sum(r.get('rejection_cause')=='physical_infeasibility' for r in arm_records),
                        'insufficient_evidence_rejections':sum(r.get('rejection_cause')=='insufficient_evidence' for r in arm_records),
                        'unclassified_rejections':sum(r.get('rejection_cause')=='unclassified_nonstationary' for r in arm_records),
                        'first_certification_slot':first['slot'] if first else None,
                        'first_certification_samples':first['samples'] if first else None,
                        'first_certification_phase':first['phase'] if first else None,
                        'certification_observed':bool(first),
                        'certification_tracking_applicable':policy.startswith('cs_'),
                        'certification_right_censored':policy.startswith('cs_') and first is None,
                        'training_attempts':training_by_arm[arm], 'samples_observed_until_end':estimates.samples[arm],
                        'startup_observations':startup_samples[arm],
                        'restricted_observations_to_first':first['samples'] if first else estimates.samples[arm],
                        'idle_opportunities_until_first_or_horizon':first['idle_opportunities'] if first and first['slot']>=0 else (0 if first else idle_opportunities),
                        'uncertified_slots_before_first':uncertified_slots_before_first[arm] if policy.startswith('cs_') else None,
                        'arrivals_before_first_certification':first['offered_before_first'] if first else offered_by_arm[arm],
                        'evidence_rejections_before_first':sum(r['status']=='rejected_evidence' and (first is None or r['arrival']<=first['slot']) for r in arm_records),
                        'inference_successes_at_end':estimates.successes[arm],
                        'inference_lower_at_end':estimates.lower(arm) if policy.startswith('cs_') else None,
                        'frozen_admission_eligible':retry_budget(estimates.lower(arm),config.epsilon_for(arm),config.deadline_for(arm)) is not None if policy in FROZEN_POLICIES else None,
                        'confidence_audit_applicable':audit and policy.startswith('cs_') and config.channel_mode=='stationary',
                        'first_miscoverage_slot':first_miscoverage[arm]['slot'] if first_miscoverage[arm] else None,
                        'first_miscoverage_samples':first_miscoverage[arm]['device_samples'] if first_miscoverage[arm] else None,
                        'miscovered_observation_updates':miscovered_updates[arm] if audit else None,
                        'miscovered_admissions':sum(r['lower']>r['true_probability_at_admission']+1e-12 for r in arm_admitted),
                        'violating_reservations':sum(r['analytical_failure_probability']>r['epsilon']+1e-12 for r in arm_admitted) if config.channel_mode=='stationary' else None,
                        'admissions_after_first_miscoverage':sum(r['observation_index_at_admission']>=first_miscoverage[arm]['observation_index'] for r in arm_admitted) if first_miscoverage[arm] else 0,
                        'violating_reservations_after_first_miscoverage':sum(r['observation_index_at_admission']>=first_miscoverage[arm]['observation_index'] and r['analytical_failure_probability']>r['epsilon']+1e-12 for r in arm_admitted) if first_miscoverage[arm] and config.channel_mode=='stationary' else 0,
                        'failure_fraction_admitted': (len(arm_admitted)-successes)/len(arm_admitted) if arm_admitted else None})
    result = {'policy': policy, 'seed': seed, 'offered': offered, 'admitted': admitted,
              'delivered': deliveries, 'failed': failed,
              'admission_fraction': admitted / offered if offered else None,
              'on_time_fraction_all_arrivals': deliveries / offered if offered else None,
              'failure_fraction_admitted': failed / admitted if admitted else None,
              'evidence_rejections': evidence_rejections, 'capacity_rejections': capacity_rejections,
              'physical_infeasibility_rejections':sum(r.get('rejection_cause')=='physical_infeasibility' for r in records),
              'insufficient_evidence_rejections':sum(r.get('rejection_cause')=='insufficient_evidence' for r in records),
              'unclassified_rejections':sum(r.get('rejection_cause')=='unclassified_nonstationary' for r in records),
              'data_attempts': data_attempts, 'training_attempts': training_attempts,
              'total_opportunities': total_opportunities,
              'resource_utilization': (data_attempts + training_attempts) / total_opportunities,
              'deliveries_per_total_opportunity': deliveries / total_opportunities,
              'mean_reserved_attempts': reservation_sum / admitted if admitted else None,
              'invalid_admission_bounds': invalid_admission_bounds,
              'unmet_analytical_targets': unmet_analytical_targets if config.channel_mode == 'stationary' else None,
              'online_training_on_certifiable': online_training_on_certifiable,
              'training_by_arm': training_by_arm,
              'training_budget': config.training_budget,
              'unused_training_budget': config.training_budget-training_attempts if config.training_budget is not None else None,
              'channel_mode': config.channel_mode, 'arrival_mode': config.arrival_mode,
              'class_metrics': classes,
              'confidence_events': audit_events,
              'horizon_checkpoints': horizon_rows,
              'confidence_audit_enabled': audit,
              'service_acks_excluded_from_inference':service_acks_excluded_from_inference,
              'forced_training_rejections':forced_training_rejections,
              'production_idle_opportunities': idle_opportunities,
              'final_samples': estimates.samples, 'final_successes': estimates.successes,
              'scope': ('stationary iid channel diagnostic' if config.channel_mode == 'stationary'
                        else 'channel-drop stress test; stationary confidence guarantee invalid')}
    assert offered == admitted + evidence_rejections + capacity_rejections
    assert evidence_rejections == (result['physical_infeasibility_rejections']+
                                  result['insufficient_evidence_rejections']+result['unclassified_rejections'])
    assert sum(estimates.samples)+service_acks_excluded_from_inference == training_attempts + data_attempts
    assert training_attempts + data_attempts <= total_opportunities
    if config.training_budget is not None:
        assert training_attempts <= config.training_budget
    return result, records
