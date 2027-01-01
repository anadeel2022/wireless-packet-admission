import unittest

from evidence_iot.rac_approx import Profile
from evidence_iot.rac_exact import RACExactPolicy


class RACExactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy=RACExactPolicy(
            (Profile(0,4,4,1.0,.5),Profile(2,4,4,1.0,.5)),
            (.2187,.2187))

    def test_native_rac_lp_reaches_published_target(self):
        self.assertEqual(len(self.policy.states),256)
        self.assertEqual(self.policy.period,4)
        for rate,target in zip(self.policy.lp_throughput,self.policy.targets):
            self.assertGreaterEqual(float(rate)+1e-8,target)
            self.assertAlmostEqual(float(rate),.21875,places=5)

    def test_rollout_tracks_native_target(self):
        result=self.policy.simulate(710101,50000)
        rates=[x/50000 for x in result['delivered_by_arm']]
        for rate,target in zip(rates,self.policy.targets):
            self.assertLess(abs(rate-target),.01)
        self.assertEqual(result['offered_by_arm'],[12500,12500])


if __name__=='__main__':
    unittest.main()
