"""Offline-only Bayesian correction stress test with hypothetical reports."""

from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy.special import logsumexp, xlogy
from scipy.stats import kendalltau, rankdata

from src.markov.interface import DEFAULT_BINS, burden_grid, initial_distribution
from src.markov.public_parameters import SCENARIO_PARAMS
from src.markov.transitions import STATE_EDGES

from .compare_representations import mixed_kernel
from .validate_uncertainty import evaluation_trace, reliability, sample_truth, write_csv


EDGES, CENTERS = burden_grid()
GROUPS = np.repeat(np.arange(3), DEFAULT_BINS // 3)
SESSIONS = 384
OBSERVATION_INTERVAL = 10
OUT = Path("results/estimation/bayesian_observation")


def correct_belief(predicted, likelihood=None):
    """Apply a category-constant likelihood, with optional batching.

    A missing likelihood leaves the prediction exactly intact. An impossible
    observation raises instead of silently replacing the predicted belief.
    """
    predicted = np.asarray(predicted, dtype=float)
    if predicted.ndim not in (1, 2) or predicted.shape[-1] != DEFAULT_BINS:
        raise ValueError("Expected one or more 300-bin predicted beliefs")
    if (
        not np.isfinite(predicted).all() or np.any(predicted < 0)
        or not np.allclose(predicted.sum(axis=-1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("Predicted beliefs must be finite, nonnegative and normalized")
    if likelihood is None:
        return predicted.copy()
    likelihood = np.asarray(likelihood, dtype=float)
    if likelihood.shape not in ((3,), predicted.shape[:-1] + (3,)):
        raise ValueError("Expected a three-category likelihood per predicted belief")
    if not np.isfinite(likelihood).all() or np.any((likelihood < 0) | (likelihood > 1)):
        raise ValueError("Categorical likelihoods must be finite and in [0, 1]")
    flat = np.all(likelihood == likelihood[..., :1], axis=-1)
    if np.all(flat) and np.all(likelihood[..., 0] > 0):
        return predicted.copy()
    with np.errstate(divide="ignore"):
        log_weighted = np.log(predicted) + np.log(likelihood[..., GROUPS])
    normalization = logsumexp(log_weighted, axis=-1, keepdims=True)
    if not np.isfinite(normalization).all():
        raise ValueError("Observation has zero probability under the prediction")
    posterior = np.exp(log_weighted - normalization)
    posterior /= posterior.sum(axis=-1, keepdims=True)
    return np.where(np.expand_dims(flat, -1), predicted, posterior)


def confusion(accuracy):
    """Symmetric artificial report channel, rows true and columns reported."""
    return np.full((3, 3), (1 - accuracy) / 2) + np.eye(3) * (3 * accuracy - 1) / 2


def generate_reports(labels, accuracy, rng):
    """Offline generator. Its output represents a sensor absent from the RAN."""
    reports = np.full(labels.shape, -1, dtype=int)
    sampled = labels[:, OBSERVATION_INTERVAL - 1::OBSERVATION_INTERVAL]
    correct = rng.random(sampled.shape) < accuracy
    alternative = (sampled + rng.integers(1, 3, size=sampled.shape)) % 3
    reports[:, OBSERVATION_INTERVAL - 1::OBSERVATION_INTERVAL] = np.where(
        correct, sampled, alternative
    )
    return reports


def replay(trace, kernels, reports, accuracy=None):
    """Consume each completed network window and only its newly arrived report."""
    sessions, duration = reports.shape
    belief = np.tile(initial_distribution(), (sessions, 1))
    probabilities = np.empty((sessions, duration, 3))
    means = np.empty((sessions, duration))
    entropies = np.empty_like(means)
    bounds = np.empty((sessions, duration, 2))
    channel = None if accuracy is None else confusion(accuracy)
    for second, exposure in enumerate(trace):
        belief = belief @ kernels[exposure]
        belief /= belief.sum(axis=1, keepdims=True)
        available = reports[:, second] >= 0
        if channel is not None and available.any():
            likelihood = channel[:, reports[available, second]].T
            belief[available] = correct_belief(belief[available], likelihood)
        probabilities[:, second] = belief.reshape(sessions, 3, DEFAULT_BINS // 3).sum(axis=2)
        means[:, second] = belief @ CENTERS
        entropies[:, second] = -xlogy(belief, belief).sum(axis=1)
        cumulative = belief.cumsum(axis=1)
        bounds[:, second, 0] = EDGES[(cumulative < 0.05).sum(axis=1)]
        bounds[:, second, 1] = EDGES[(cumulative < 0.95).sum(axis=1) + 1]
    return probabilities, means, entropies, bounds


def rank_discrimination(high, outcomes):
    """Mean same-second High/non-High AUC, with half credit for ties."""
    auc = []
    for risk, high_label in zip(high.T, outcomes.T):
        positives = int(high_label.sum())
        negatives = len(high_label) - positives
        if positives and negatives:
            ranks = rankdata(risk)
            auc.append((ranks[high_label].sum() - positives * (positives + 1) / 2)
                       / (positives * negatives))
    return float(np.mean(auc))


def temporal_rank_agreement(left, right):
    scores = [
        kendalltau(a, b).statistic for a, b in zip(left.T, right.T)
        if np.ptp(a) > 0 and np.ptp(b) > 0
    ]
    return float(np.mean(scores))


def metrics(result, truth, labels):
    probabilities, means, entropy, bounds = result
    actual = np.eye(3)[labels]
    true_probability = np.take_along_axis(probabilities, labels[..., None], axis=-1)[..., 0]
    high = probabilities[..., 2]
    high_outcome = labels == 2
    ece = [
        reliability(probabilities[..., index].ravel(), actual[..., index].ravel())[1]
        for index in range(3)
    ]
    return {
        "brier": np.mean(np.sum((probabilities - actual) ** 2, axis=-1)),
        "log_loss": -np.log(np.maximum(true_probability, 1e-15)).mean(),
        "high_brier": np.mean((high - high_outcome) ** 2),
        "high_mae_to_indicator": np.mean(np.abs(high - high_outcome)),
        "burden_mae": np.mean(np.abs(means - truth)),
        "macro_ece": np.mean(ece),
        "high_ece": ece[-1],
        "mean_entropy_nats": entropy.mean(),
        "coverage_90": np.mean((truth >= bounds[..., 0]) & (truth <= bounds[..., 1])),
        "mean_width_90": np.mean(bounds[..., 1] - bounds[..., 0]),
        "mean_same_second_auc": rank_discrimination(high, high_outcome),
    }


def benchmark(kernel):
    likelihood = confusion(0.85)[:, 1]
    belief = np.full(DEFAULT_BINS, 1 / DEFAULT_BINS)
    timings = []
    for name in ("predict", "correct"):
        samples = []
        for _ in range(7):
            start = perf_counter_ns()
            for _ in range(500):
                if name == "predict":
                    updated = belief @ kernel
                    updated /= updated.sum()
                else:
                    correct_belief(belief, likelihood)
            samples.append((perf_counter_ns() - start) / 500 / 1000)
        timings.append({"operation": name, "median_us": median(samples)})
    return timings


def main():
    trace = evaluation_trace()
    kernels = {exposure: mixed_kernel(DEFAULT_BINS, exposure) for exposure in set(trace)}
    shifted = replace(SCENARIO_PARAMS, recovery_base=0.0032)
    rows = []
    seeds = np.random.SeedSequence(7901).spawn(4)
    for index, (world, params) in enumerate((
        ("nominal", SCENARIO_PARAMS), ("slower_recovery", shifted)
    )):
        truth = sample_truth(
            trace, world, SESSIONS, np.random.default_rng(seeds[index]),
            design={world: ((params,), (1,), 0.0)},
        )
        labels = np.searchsorted(STATE_EDGES, truth, side="right")
        # Common random numbers pair the strong and weak channels.
        strong = generate_reports(labels, 0.85, np.random.default_rng(seeds[index + 2]))
        weak = generate_reports(labels, 0.50, np.random.default_rng(seeds[index + 2]))
        base = replay(trace, kernels, strong)
        weak_matched = replay(trace, kernels, weak, 0.50)
        for model, result in (
            ("prediction_only", base),
            ("flat", replay(trace, kernels, strong, 1 / 3)),
            ("informative", replay(trace, kernels, strong, 0.85)),
            ("weak", weak_matched),
            ("overconfident", replay(trace, kernels, weak, 0.98)),
        ):
            if model == "flat":
                for actual, expected in zip(result, base):
                    np.testing.assert_array_equal(actual, expected)
            high_error = (
                np.abs(result[0][..., 2] - weak_matched[0][..., 2]).mean()
                if model == "overconfident" else ""
            )
            rows.append({
                "world": world, "model": model, **metrics(result, truth, labels),
                "high_mae_vs_matching_weak_channel": high_error,
                "high_rank_tau_vs_matching_weak_channel": temporal_rank_agreement(
                    result[0][..., 2], weak_matched[0][..., 2]
                ) if model == "overconfident" else "",
            })
        print(f"Scored {world}: {SESSIONS} synthetic sessions", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "scores.csv", rows)
    write_csv(OUT / "runtime.csv", benchmark(kernels[trace[0]]))


if __name__ == "__main__":
    main()
