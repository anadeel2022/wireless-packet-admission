"""Exogenous traffic and latent Bernoulli outcomes, isolated from policies."""
import hashlib


def uniform(seed, *key):
    payload = repr((seed,) + key).encode('ascii')
    number = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), 'big')
    return (number + .5) / 18446744073709551616


class Environment:
    """Policies see arrivals and attempted ACKs, never potential outcomes.

    Bursty traffic is a shared exogenous two-state modulation of Bernoulli
    arrivals. Its initial state is stationary, with symmetric state transitions.
    Channel drop is a misspecification stress test, not a guaranteed model.
    """
    def __init__(self, config, seed):
        self.config, self.seed = config, seed
        state = uniform(seed, 'burst_initial') < .5
        self.burst_states = []
        for t in range(config.slots):
            if uniform(seed, 'burst_transition', t) < config.burst_switch_probability:
                state = not state
            self.burst_states.append(state)

    def arrivals(self, t):
        if t >= self.config.slots:
            return []
        c = self.config
        multiplier = (1.8 if self.burst_states[t] else .2) if c.arrival_mode == 'bursty' else 1.0
        rates = c.arrival_rates or (c.arrival_probability,) * len(c.probabilities)
        return [arm for arm, rate in enumerate(rates)
                if uniform(self.seed, 'arrival', t, arm) < min(1.0, multiplier * rate)]

    def true_probability(self, arm, t):
        c = self.config
        if c.channel_mode == 'drop' and t >= int(c.slots * c.shift_fraction):
            return max(.001, c.probabilities[arm] - c.drop_size)
        return c.probabilities[arm]

    def attempt(self, arm, t, resource):
        return uniform(self.seed, 'channel', t, resource, arm) < self.true_probability(arm, t)
