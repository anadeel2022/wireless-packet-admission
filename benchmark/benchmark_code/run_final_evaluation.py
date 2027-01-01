"""Run matched-information, sensitivity, scale, and block-bound analyses."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from dataclasses import asdict
from pathlib import Path

from evidence_iot.block_bound import exact_block_lower_bound, exact_horizon_expectation
from evidence_iot.published_lldf import simulate_lldf
from evidence_iot.rac_approx import Profile
from evidence_iot.rac_exact import RACExactPolicy
from evidence_iot.simulation import Config, simulate


def main_cases():
    common = dict(slots=130, training_slots=6, production_training_slots=10,
                  training_budget=16, single_radio=True, deadline=3,
                  epsilon=.30, delta=.05, admission_order='rotate')
    cases = []
    for rate in (.03, .35, .70):
        cfg = Config(probabilities=(.90, .83), arrival_probability=rate,
                     **common)
        cases.append((f'load_{rate:.2f}', cfg))
    cfg = Config(probabilities=(.92, .78), slots=130, training_slots=6,
                 production_training_slots=10, training_budget=16,
                 single_radio=True, arrival_probability=.35,
                 device_deadlines=(2, 3), device_epsilons=(.55, .35),
                 delta=.05, admission_order='rotate')
    cases.append(('heterogeneous', cfg))
    return cases


def write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scalar_row(scenario, seed, method, result, device_deliveries=None):
    classes = result.get('class_metrics', [])
    return {
        'scenario': scenario, 'seed': seed, 'method': method,
        'deliveries': result.get('delivered'),
        'offered': result.get('offered'),
        'admitted': result.get('admitted'),
        'failed_admitted': result.get('failed'),
        'empirical_failure_fraction': result.get('failure_fraction_admitted'),
        'training_attempts': result.get('training_attempts', 0),
        'unmet_target_admissions': result.get('unmet_analytical_targets'),
        'device_deliveries': json.dumps(device_deliveries or []),
        'device_admitted': json.dumps([int(x['admitted']) for x in classes]),
        'device_failed': json.dumps([int(x['failed']) for x in classes]),
        'device_targets': json.dumps([float(x['epsilon']) for x in classes]),
    }


def run_main(seed_start, seeds, out):
    rows, lp_rows = [], []
    for name, cfg in main_cases():
        rates = cfg.arrival_rates or (cfg.arrival_probability,) * len(cfg.probabilities)
        deadlines = tuple(cfg.deadline_for(i) for i in range(len(cfg.probabilities)))
        targets = tuple(x / 2 for x in rates)
        profiles = tuple(Profile(0, 1, deadlines[i], rates[i], cfg.probabilities[i])
                         for i in range(len(cfg.probabilities)))
        rac = RACExactPolicy(profiles, targets)
        lp_rows.append({'scenario': name, 'states': len(rac.states),
                        'period': rac.period, 'lp_status': rac.lp_status,
                        'lp_rates': json.dumps(rac.lp_throughput),
                        'throughput_floors': json.dumps(targets),
                        'zero_occupancy_states': rac.zero_occupancy_states,
                        'action_smoothing': rac.action_smoothing})
        print(f'{name}: solved RAC occupancy LP; state count={len(rac.states)}', flush=True)
        for seed in range(seed_start, seed_start + seeds):
            for policy, label in (("cs_beta_train_freeze", "Confidence-bound, frozen training"),
                                  ("plugin_train_freeze", "Matched-budget plug-in MLE")):
                result, _ = simulate(cfg, policy, seed, audit=False)
                devices = [int(x['delivered']) for x in result['class_metrics']]
                rows.append(scalar_row(name, seed, label, result, devices))
            start = cfg.production_training_slots
            lldf = simulate_lldf(cfg, seed, targets, start=start)
            rac_run = rac.simulate(seed, cfg.slots - start, start_slot=start)
            rows.append(scalar_row(name, seed,
                                   'Known-channel L-LDF implementation', lldf,
                                   lldf.get('delivered_by_arm')))
            rows.append(scalar_row(name, seed,
                                   'Known-channel RAC LP policy rollout', rac_run,
                                   rac_run.get('delivered_by_arm')))
        print(f'{name}: completed {seeds} paired seeds', flush=True)
    write_csv(out / 'main_runs.csv', rows)
    write_csv(out / 'rac_lp_solutions.csv', lp_rows)
    return rows


def _freeze_config(base, total_budget=None, delta=None, probabilities=None):
    startup = base.training_slots
    budget = base.training_budget if total_budget is None else total_budget
    forced = budget - startup
    return Config(
        probabilities=base.probabilities if probabilities is None else probabilities,
        slots=base.slots, capacity=1, arrival_probability=base.arrival_probability,
        deadline=base.deadline, epsilon=base.epsilon,
        delta=base.delta if delta is None else delta,
        training_slots=startup, production_training_slots=forced,
        training_budget=budget, single_radio=True, admission_order='rotate',
        device_deadlines=base.device_deadlines, device_epsilons=base.device_epsilons,
        arrival_rates=base.arrival_rates)


def run_sensitivities(seed_start, seeds, out):
    base = main_cases()[1][1]
    rows = []
    variants = []
    for budget in (6, 10, 16, 24, 32):
        variants.append(('training_budget', str(budget), _freeze_config(base, total_budget=budget)))
    for delta in (.01, .05, .10):
        variants.append(('confidence_delta', f'{delta:g}', _freeze_config(base, delta=delta)))
    link_sets = ((.65, .55), (.75, .65), (.85, .75), (.90, .83), (.95, .90))
    for idx, probabilities in enumerate(link_sets):
        variants.append(('link_quality', f'{probabilities[0]:.2f}_{probabilities[1]:.2f}',
                         _freeze_config(base, probabilities=probabilities)))
    for kind, level, cfg in variants:
        for seed in range(seed_start, seed_start + seeds):
            for policy, label in (("cs_beta_train_freeze", "Confidence-bound, frozen training"),
                                  ("plugin_train_freeze", "Matched-budget plug-in MLE")):
                result, _ = simulate(cfg, policy, seed, audit=False)
                rows.append({'axis': kind, 'level': level, 'seed': seed,
                             'method': label, 'deliveries': result['delivered'],
                             'offered': result['offered'], 'admitted': result['admitted'],
                             'failed_admitted': result['failed'],
                             'empirical_failure_fraction': result['failure_fraction_admitted'],
                             'training_attempts': result['training_attempts'],
                             'unmet_target_admissions': result['unmet_analytical_targets']})
        print(f'{kind}={level}: completed {seeds} paired seeds', flush=True)
    write_csv(out / 'sensitivity_runs.csv', rows)
    return rows


def run_scale(seed_start, seeds, out):
    rows = []
    for m in (2, 3, 4, 6):
        probabilities = tuple(.91 - .05*i for i in range(m))
        rates = tuple(.15 for _ in range(m))
        startup, forced = 3*m, 5*m
        cfg = Config(probabilities=probabilities, slots=120+forced,
                     capacity=1, arrival_probability=.15, deadline=3,
                     epsilon=.30, delta=.05, training_slots=startup,
                     production_training_slots=forced, training_budget=8*m,
                     single_radio=True, admission_order='rotate',
                     device_deadlines=tuple(3 for _ in range(m)),
                     device_epsilons=tuple(.30 for _ in range(m)),
                     arrival_rates=rates)
        for seed in range(seed_start, seed_start + seeds):
            for policy, label in (("cs_beta_train_freeze", "Confidence-bound, frozen training"),
                                  ("plugin_train_freeze", "Matched-budget plug-in MLE")):
                result, _ = simulate(cfg, policy, seed, audit=False)
                rows.append({'devices':m,'seed':seed,'method':label,
                             'deliveries':result['delivered'],'offered':result['offered'],
                             'admitted':result['admitted'],'failed_admitted':result['failed'],
                             'training_attempts':result['training_attempts'],
                             'training_fraction_of_horizon':result['training_attempts']/cfg.slots,
                             'delivery_fraction_offered':result['delivered']/result['offered'] if result['offered'] else 0,
                             'empirical_failure_fraction':result['failure_fraction_admitted']})
        print(f'device scale m={m}: completed {seeds} paired seeds', flush=True)
    write_csv(out / 'scale_runs.csv', rows)
    return rows


def run_block_bounds(out):
    rows, components = [], []
    main_runs = list(csv.DictReader((out / 'main_runs.csv').open(newline='', encoding='utf-8')))
    for name, cfg in main_cases():
        m = len(cfg.probabilities)
        rates = cfg.arrival_rates or (cfg.arrival_probability,) * m
        deadlines = tuple(cfg.deadline_for(i) for i in range(m))
        eps = tuple(cfg.epsilon_for(i) for i in range(m))
        result = exact_block_lower_bound(cfg.probabilities, rates, deadlines,
                                         eps, horizon=cfg.slots-cfg.production_training_slots,
                                         block_length=12, delta=cfg.delta,
                                         startup=cfg.training_slots,
                                         forced=cfg.production_training_slots,
                                         radio_start=cfg.production_training_slots)
        exact = exact_horizon_expectation(cfg.probabilities, rates, deadlines, eps,
                                          horizon=cfg.slots-cfg.production_training_slots,
                                          delta=cfg.delta,
                                          startup=cfg.training_slots,
                                          forced=cfg.production_training_slots,
                                          radio_start=cfg.production_training_slots)
        if result['lower_bound'] > exact + 1e-9:
            raise AssertionError(f'{name}: block lower bound exceeds exact expectation')
        monte_carlo = [int(r['deliveries']) for r in main_runs
                       if r['scenario'] == name and
                       r['method'] == 'Confidence-bound, frozen training']
        mc_mean = statistics.mean(monte_carlo)
        mc_se = statistics.stdev(monte_carlo) / (len(monte_carlo) ** .5) if len(monte_carlo) > 1 else 0.0
        rows.append({'scenario':name,'horizon':cfg.slots-cfg.production_training_slots,
                     'block_length':12,'exact_block_lower_bound':result['lower_bound'],
                     'exact_full_policy_expectation':exact,
                     'bound_to_exact_ratio':result['lower_bound']/exact if exact else 0,
                     'monte_carlo_mean':mc_mean,'monte_carlo_seed_se':mc_se,
                     'mc_minus_exact_z':(mc_mean-exact)/mc_se if mc_se else '',
                     'gate_vectors':len(result['gate_distribution']),
                     'scope':result['scope']})
        for item in result['components']:
            components.append({'scenario':name,**item})
        print(f'{name}: exact block lower bound={result["lower_bound"]:.6f}; '
              f'exact expectation={exact:.6f}; ratio={result["lower_bound"]/exact:.3f}', flush=True)
    write_csv(out / 'block_bound_summary.csv', rows)
    write_csv(out / 'block_bound_components.csv', components)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=1000,
                        help='paired seeds for the four main scenarios')
    parser.add_argument('--sensitivity-seeds', type=int, default=300,
                        help='paired seeds for sensitivity and network-scale runs')
    parser.add_argument('--seed-start', type=int, default=348101)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--skip-sensitivity', action='store_true')
    parser.add_argument('--skip-scale', action='store_true')
    parser.add_argument('--skip-block-bound', action='store_true')
    args = parser.parse_args()
    if args.seeds < 2 or args.sensitivity_seeds < 2:
        parser.error('Use at least two seeds for uncertainty estimates')
    args.output.mkdir(parents=True, exist_ok=True)
    main_rows = run_main(args.seed_start, args.seeds, args.output)
    if not args.skip_sensitivity:
        run_sensitivities(args.seed_start + 1_000_000, args.sensitivity_seeds, args.output)
    if not args.skip_scale:
        run_scale(args.seed_start + 2_000_000, args.sensitivity_seeds, args.output)
    if not args.skip_block_bound:
        run_block_bounds(args.output)
    manifest = {'seed_start_main':args.seed_start,'main_seeds':args.seeds,
                'sensitivity_seeds':args.sensitivity_seeds,
                'main_methods':['Confidence-bound, frozen training',
                                'Matched-budget plug-in MLE',
                                'Known-channel L-LDF implementation',
                                'Known-channel RAC LP policy rollout'],
                'comparison_note':'Only the first two methods have matched training resources. L-LDF and RAC are known-channel contextual references.',
                'main_scenarios':[{'name':n,'config':asdict(c)} for n,c in main_cases()],
                'main_rows':len(main_rows)}
    (args.output / 'run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'All requested analyses completed in {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
