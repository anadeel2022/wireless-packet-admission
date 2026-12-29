"""Re-run the original two frozen gates. Keep the archive separate from the new solver."""
from pathlib import Path
import sys, json
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base/'archive'))
from evidence_iot.simulation import Config, simulate
from evidence_iot.statistics import retry_budget


def replay(part):
    scenario, rows = part
    het = scenario == 'heterogeneous'
    cfg = Config(probabilities=(.92, .78) if het else (.90, .83), slots=130, training_slots=6,
        production_training_slots=10, training_budget=16, single_radio=True,
        device_deadlines=(2, 3) if het else (3, 3), device_epsilons=(.55, .35) if het else (.30, .30),
        arrival_probability=.35 if het else float(scenario.split('_')[1]), delta=.05, admission_order='rotate')
    out = []
    for r in rows.itertuples():
        cs = r.method.startswith('Confidence')
        v, rec = simulate(cfg, 'cs_beta_train_freeze' if cs else 'plugin_train_freeze', int(r.seed), audit=True)
        for k, u in [('offered', 'offered'), ('admitted', 'admitted'), ('delivered', 'deliveries'), ('failed', 'failed_admitted')]:
            assert v[k] == getattr(r, u), (scenario, r.seed, k, v[k], getattr(r, u))
        assert all(q['status'] != 'pending' for q in rec)
        miss = sum(q['attempts'] != q['reserved'] for q in rec if q['status'] == 'failed_budget')
        early = sum(q['attempts'] < q['reserved'] for q in rec if q['status'] == 'delivered')
        assert not miss
        row = dict(scenario=scenario, method='CS' if cs else 'MLE', seed=r.seed, offered=v['offered'],
            training=v['forced_training_rejections'], closed=v['evidence_rejections'] - v['forced_training_rejections'],
            capacity=v['capacity_rejections'], admitted=v['admitted'], delivered=v['delivered'], failed=v['failed'],
            earlyACK=early, shortfall=miss, attempts=v['data_attempts'])
        for i, c in enumerate(v['class_metrics']):
            l = c['inference_lower_at_end'] if cs else v['final_successes'][i]/8
            k = retry_budget(l, cfg.epsilon_for(i), cfg.deadline_for(i))
            row.update({f'S{i}':v['final_successes'][i], f'L{i}':l, f'K{i}':k or 0,
                f'risk{i}':(1 - cfg.probabilities[i])**k if k else None,
                f'prefixFail{i}':c['miscovered_observation_updates'] > 0 if cs else None,
                f'endpointFail{i}':l > cfg.probabilities[i] if cs else None})
        out.append(row)
    return out


if __name__ == '__main__':
    old = pd.read_csv(base/'archive/main_runs.csv')
    parts = old[old.method.str.startswith(('Confidence', 'Matched'))].groupby('scenario')
    with ProcessPoolExecutor(max_workers=4) as ex:
        a = pd.DataFrame([row for rows in ex.map(replay, parts) for row in rows])
    a.to_csv(base/'data/replay.csv.gz', index=False)
    a['post'] = a.offered - a.training
    a['anyClosed'] = (a.K0 == 0)|(a.K1 == 0)
    a['misPrefix'] = a.prefixFail0.eq(True)|a.prefixFail1.eq(True)
    a['misEnd'] = a.endpointFail0.eq(True)|a.endpointFail1.eq(True)
    s = a.groupby(['scenario', 'method'])[['offered', 'post', 'training', 'closed', 'capacity', 'admitted', 'delivered', 'failed', 'anyClosed', 'earlyACK', 'shortfall', 'misPrefix', 'misEnd']].sum()
    s.loc[(slice(None), 'MLE'), ['misPrefix', 'misEnd']] = None
    s.to_csv(base/'data/replay_summary.csv')
    print(s.to_string())
    b = pd.read_csv(base/'archive/scale_runs.csv')
    b.groupby(['devices', 'method'])[['offered', 'admitted', 'deliveries', 'failed_admitted']].sum().to_csv(base/'data/old_scale.csv')
