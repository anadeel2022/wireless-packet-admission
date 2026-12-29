"""Existing anytime inference tools; no novelty is claimed for these bounds."""
import math


def retry_budget(p, epsilon, maximum):
    if not 0 <= p <= 1 or not 0 < epsilon < 1 or maximum < 1:
        raise ValueError('Invalid probability, failure tolerance, or horizon')
    if p == 0:
        return None
    if p == 1:
        return 1
    # Direct log comparison avoids off-by-one errors at integer thresholds.
    log_failure = math.log1p(-p)
    for k in range(1, maximum + 1):
        if k * log_failure <= math.log(epsilon) + 1e-12:
            return k
    return None


def hoeffding_lower(successes, samples, delta, arms):
    if samples == 0:
        return 0.0
    return max(0.0, successes / samples - math.sqrt(
        math.log(arms * samples * (samples + 1) / delta) / (2 * samples)))


def beta_mixture_lower(successes, samples, delta, arms):
    """Lower endpoint of the beta(.5,.5) mixture confidence sequence.

    For each candidate Bernoulli mean p, integrate the likelihood ratio
    against a beta prior. Ville's inequality and an arm union bound give
    simultaneous coverage. Requires stationary, predictable iid arm sampling.
    This is a two-sided mixture set; its lower endpoint is used for service.
    """
    if samples == 0 or successes == 0:
        return 0.0
    failures = samples - successes
    log_beta = (math.lgamma(successes + .5) + math.lgamma(failures + .5)
                - math.lgamma(samples + 1) - 2 * math.lgamma(.5))
    threshold = math.log(arms / delta)
    def log_ratio(p):
        value = log_beta - successes * math.log(p)
        if failures:
            value -= failures * math.log1p(-p)
        return value
    low, high = 0.0, successes / samples
    for _ in range(55):
        mid = (low + high) / 2
        if log_ratio(mid) > threshold:
            low = mid
        else:
            high = mid
    return low  # Conservative endpoint after numerical bisection.


def beta_certifies(successes, samples, threshold, delta, arms):
    """Equivalent threshold crossing test without expensive root finding."""
    if samples == 0 or successes / samples < threshold:
        return False
    failures = samples - successes
    log_ratio = (math.lgamma(successes + .5) + math.lgamma(failures + .5)
                 - math.lgamma(samples + 1) - 2 * math.lgamma(.5)
                 - successes * math.log(threshold) - failures * math.log1p(-threshold))
    return log_ratio >= math.log(arms / delta)
