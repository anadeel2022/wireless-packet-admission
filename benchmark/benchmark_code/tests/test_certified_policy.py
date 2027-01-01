import unittest

from evidence_iot.packing import reserve
from evidence_iot.simulation import Config, simulate


class CertifiedPolicyTests(unittest.TestCase):
    def config(self, devices=2):
        return Config(
            probabilities=tuple(.91 - .05*i for i in range(devices)),
            slots=60, capacity=1, arrival_probability=.18,
            deadline=3, epsilon=.30, delta=.05,
            training_slots=3*devices,
            production_training_slots=5*devices,
            training_budget=8*devices, single_radio=True,
            admission_order='rotate',
            device_deadlines=tuple(2 + (i % 2) for i in range(devices)),
            device_epsilons=tuple(.55 if i % 2 == 0 else .35 for i in range(devices)),
            arrival_rates=tuple(.18 for _ in range(devices)))

    def test_frozen_confidence_and_plugin_share_training_cost(self):
        c = self.config(2)
        for policy in ('cs_beta_train_freeze', 'plugin_train_freeze'):
            result, records = simulate(c, policy, 49381)
            self.assertEqual(result['training_attempts'], 16)
            self.assertEqual(sum(result['final_samples']), 16)
            self.assertEqual(result['offered'], result['admitted'] +
                             result['evidence_rejections'] + result['capacity_rejections'])
            for row in records:
                if row['status'] in ('delivered', 'failed_budget'):
                    self.assertLessEqual(row['attempts'], row['reserved'])
                    if row['status'] == 'failed_budget':
                        self.assertEqual(row['attempts'], row['reserved'])

    def test_reservation_simulation_across_device_counts(self):
        for devices in (2, 3, 4):
            result, rows = simulate(self.config(devices), 'cs_beta_train_freeze',
                                    8000 + devices)
            self.assertEqual(result['training_attempts'], 8*devices)
            self.assertEqual(result['offered'], result['admitted'] +
                             result['evidence_rejections'] + result['capacity_rejections'])
            self.assertTrue(all(r['status'] != 'pending' for r in rows))
            counted = sum(r.get('analytical_failure_probability') is not None and
                          r['analytical_failure_probability'] > r['epsilon'] + 1e-12
                          for r in rows)
            self.assertEqual(result['unmet_analytical_targets'], counted)

    def test_all_failure_branch_preserves_reservation_until_deadlines(self):
        # A small edge case checks the induction used by the risk proposition:
        # after the assigned slot is consumed by a failure, the residual job
        # demands must still admit a complete schedule from the next slot.
        jobs = {
            'a': {'deadline': 2, 'remaining': 2},
            'b': {'deadline': 3, 'remaining': 1},
            'c': {'deadline': 2, 'remaining': 1},
        }
        for t in range(4):
            demand = [(jid, x['deadline'], x['remaining'])
                      for jid, x in jobs.items()]
            plan = reserve(demand, t, capacity=1)
            self.assertIsNotNone(plan)
            self.assertEqual(sum(len(slots) for slots in plan.values()),
                             sum(x['remaining'] for x in jobs.values()))
            selected = [jid for jid, slots in plan.items() if t in slots]
            self.assertLessEqual(len(selected), 1)
            for jid in selected:
                jobs[jid]['remaining'] -= 1  # force a failed ACK
                if jobs[jid]['remaining'] == 0:
                    del jobs[jid]
            if jobs:
                residual = [(jid, x['deadline'], x['remaining'])
                            for jid, x in jobs.items()]
                self.assertIsNotNone(reserve(residual, t + 1, capacity=1))
        self.assertFalse(jobs)


if __name__ == '__main__':
    unittest.main()
