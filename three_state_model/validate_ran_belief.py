"""Reproducible synthetic validation; no human labels or simulator access."""

from math import log
from random import Random

from empirical_markov import BASELINE, MATRICES
from ran_belief import DEFAULT_PRIOR, ThreeStateBeliefEstimator, WINDOW_SECONDS

SEED = 491
SESSIONS = 6000
INPUTS = {"good": (15.0, .01), "moderate": (35.0, .03), "poor": (60.0, .09)}
HISTORIES = (
    ("good", "good", "good"),
    ("moderate", "moderate", "moderate"),
    ("poor", "poor", "poor"),
    ("good", "poor", "moderate"),
    ("poor", "good", "moderate"),
    ("moderate", "poor", "good"),
)


def _draw(probabilities, rng):
    u = rng.random()
    if u < probabilities[0]:
        return 0
    return 1 if u < probabilities[0] + probabilities[1] else 2


def _scores(forecasts):
    n = len(forecasts)
    accuracy = sum(max(range(3), key=p.__getitem__) == state for p, state in forecasts) / n
    brier = sum(sum((value - (i == state)) ** 2 for i, value in enumerate(p))
                for p, state in forecasts) / n
    nll = -sum(log(max(p[state], 1e-15)) for p, state in forecasts) / n
    entropy = -sum(sum(x * log(x) for x in p if x > 0) for p, _ in forecasts) / n
    bins = [[0., 0] for _ in range(10)]
    for p, state in forecasts:
        cell = bins[min(int(p[2] * 10), 9)]
        cell[0] += p[2]
        cell[1] += state == 2
    ece = sum(abs(pred_sum - event_count) for pred_sum, event_count in bins) / n
    high_mean = sum(p[2] for p, _ in forecasts) / n
    high_rate = sum(state == 2 for _, state in forecasts) / n
    return accuracy, brier, nll, entropy, ece, high_mean, high_rate


def simulate(world, *, missing_middle=False, baseline_only=False):
    """Run shared public traces; simulated hidden state goes only to scoring."""
    rng = Random(SEED)
    estimator = ThreeStateBeliefEstimator()
    forecasts = []
    truth_prior = (.8, .15, .05) if world == "startup_shift" else DEFAULT_PRIOR
    for session in range(SESSIONS):
        history = HISTORIES[session % len(HISTORIES)]
        estimator.initialize_user(session, timestamp_s=0)
        state = _draw(truth_prior, rng)
        for step, regime in enumerate(history, 1):
            blind = baseline_only or (missing_middle and step == 2)
            delay, expiry = (None, None) if blind else INPUTS[regime]
            guess = estimator.update_user(session, timestamp_s=WINDOW_SECONDS * step,
                                          delay_ms=delay, deadline_expiry_ratio=expiry)
            truth = BASELINE if world == "zero_network_effect" else MATRICES[regime]
            state = _draw(truth[state], rng)
            forecasts.append((guess.probabilities, state))
        estimator.remove_user(session)
    return _scores(forecasts)


def main():
    print(f"Seed {SEED}; {SESSIONS} independent simulated sessions; horizons 60/120/180 s pooled")
    print("case,accuracy,brier,nll,entropy,high_ece,mean_high,observed_high")
    for name, world, missing, baseline in [
        ("matched", "matched", False, False),
        ("matched_no_telemetry", "matched", False, True),
        ("matched_missing_middle", "matched", True, False),
        ("zero_network_effect", "zero_network_effect", False, False),
        ("zero_network_effect_no_telemetry", "zero_network_effect", False, True),
        ("startup_shift", "startup_shift", False, False),
    ]:
        values = simulate(world, missing_middle=missing, baseline_only=baseline)
        print(name + "," + ",".join(f"{v:.5f}" for v in values))


if __name__ == "__main__":
    main()
