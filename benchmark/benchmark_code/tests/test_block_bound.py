import unittest

from evidence_iot.block_bound import (
    exact_block_lower_bound,
    exact_horizon_expectation,
    exact_short_horizon_expectation,
    gate_distribution,
)


class BlockBoundTests(unittest.TestCase):
    def setUp(self):
        self.p = (.90, .83)
        self.lam = (.12, .09)
        self.d = (3, 2)
        self.eps = (.30, .55)

    def test_training_gate_distribution_is_normalized(self):
        gates = gate_distribution(self.p, self.d, self.eps, .05, 6, 10)
        self.assertAlmostEqual(sum(gates.values()), 1.0, places=12)
        self.assertTrue(all(len(g) == 2 for g in gates))

    def test_exact_block_sum_does_not_exceed_exact_short_horizon_value(self):
        for horizon, block_length in ((4, 2), (8, 3), (12, 4)):
            lower = exact_block_lower_bound(
                self.p, self.lam, self.d, self.eps, horizon=horizon,
                block_length=block_length)
            exact = exact_short_horizon_expectation(
                self.p, self.lam, self.d, self.eps, horizon=horizon)
            self.assertLessEqual(lower['lower_bound'], exact + 1e-10)

    def test_empty_traffic_has_zero_block_value(self):
        out = exact_block_lower_bound(self.p, (0.0, 0.0), self.d,
                                      self.eps, horizon=6, block_length=3)
        self.assertAlmostEqual(out['lower_bound'], 0.0, places=12)

    def test_all_main_scenario_bounds_below_exact_120_slot_expectation(self):
        cases = [
            ((.90,.83),(.03,.03),(3,3),(.30,.30)),
            ((.90,.83),(.35,.35),(3,3),(.30,.30)),
            ((.90,.83),(.70,.70),(3,3),(.30,.30)),
            ((.92,.78),(.35,.35),(2,3),(.55,.35)),
        ]
        for p, lam, d, eps in cases:
            bound = exact_block_lower_bound(p,lam,d,eps,horizon=120,block_length=12)
            exact = exact_horizon_expectation(p,lam,d,eps,horizon=120)
            self.assertLessEqual(bound['lower_bound'], exact + 1e-9)


if __name__ == '__main__':
    unittest.main()
