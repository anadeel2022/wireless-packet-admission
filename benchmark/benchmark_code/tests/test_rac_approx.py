import unittest

from evidence_iot.rac_approx import Profile, RACApproxPolicy


class RACApproxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profiles=(Profile(0,4,4,1.0,0.5),Profile(2,4,4,1.0,0.5))
        cls.policy=RACApproxPolicy(cls.profiles,(0.2187,0.2187))

    def test_native_figure7_target_is_lp_feasible(self):
        self.assertEqual(self.policy.period,4)
        for actual,target in zip(self.policy.lp_throughput,self.policy.targets):
            self.assertGreaterEqual(float(actual)+1e-8,target)

    def test_product_coupling_is_a_probability_distribution(self):
        for phase in range(self.policy.period):
            for masks in ((0,0),(8,0),(0,8),(2,4),(1,1)):
                distribution=self.policy.action_distribution(phase,masks)
                self.assertAlmostEqual(float(distribution.sum()),1.0,places=12)
                self.assertTrue(all(float(x)>=0 for x in distribution))

    def test_native_smoke_rollout_counts_and_deadline_drain(self):
        result=self.policy.simulate(710101,6000)
        self.assertEqual(result['offered_by_arm'],[1500,1500])
        self.assertTrue(all(d<=o for d,o in zip(result['delivered_by_arm'],result['offered_by_arm'])))
        self.assertEqual(result['coupling_fallbacks'],0)


if __name__=='__main__':
    unittest.main()
