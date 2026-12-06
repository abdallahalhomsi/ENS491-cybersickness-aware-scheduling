"""Focused offline validation of experimental uncertainty-aware predictors."""

import argparse
import csv
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from src.markov.dynamics import Exposure, latent_step
from src.markov.interface import burden_grid, initial_distribution
from src.markov.public_parameters import SCENARIO_PARAMS
from src.markov.ran_prediction import MOTION_LEVELS, MOTION_WEIGHTS, RANObservation
from src.markov.transitions import STATE_EDGES

from .uncertain_belief import (
    MODELS,
    MOTION_PERSISTENCE,
    TYPE_PARAMS,
    TYPE_WEIGHTS,
    UncertainPredictor,
    summarize,
)


SEED = 491
DESIGN = {
    "fixed_iid": ((SCENARIO_PARAMS,), (1,), 0.0),
    "persistent_type": (TYPE_PARAMS, TYPE_WEIGHTS, 0.0),
    "persistent_motion": ((SCENARIO_PARAMS,), (1,), MOTION_PERSISTENCE),
    "joint_shift": (
        tuple(replace(params, recovery_base=params.recovery_base * 1.1) for params in TYPE_PARAMS),
        TYPE_WEIGHTS,
        0.95,
    ),
}


def evaluation_trace():
    """Completed one-second windows, shared by all predictors and worlds."""
    good = RANObservation(0.0, 0.0)
    poor = RANObservation(0.8, 0.7)
    return [good] * 60 + [poor] * 60 + [good] * 60


def forecast(trace):
    predictions = {}
    for model in MODELS:
        predictor = UncertainPredictor(model)
        predictions[model] = [summarize(predictor.update(observation)) for observation in trace]
    return predictions


def sample_truth(
    trace, world, sessions, rng, *, design=DESIGN,
    initial_belief=None, motion_weights=MOTION_WEIGHTS,
):
    """Offline-only continuous burden trajectories with privileged draws."""
    parameters, weights, persistence = design[world]
    type_indices = rng.choice(len(parameters), size=sessions, p=weights)
    regimes = rng.choice(len(MOTION_LEVELS), size=(sessions, len(trace)), p=motion_weights)
    stays = rng.random(regimes.shape) < persistence
    for second in range(1, len(trace)):
        regimes[:, second] = np.where(stays[:, second], regimes[:, second - 1], regimes[:, second])
    exposures = [
        [Exposure(motion=level, delay=obs.delay, expiry=obs.expiry) for level in MOTION_LEVELS]
        for obs in trace
    ]
    _, centers = burden_grid()
    initial_burdens = (
        np.full(sessions, initial_distribution() @ centers)
        if initial_belief is None
        else rng.choice(centers, size=sessions, p=initial_belief)
    )
    truth = np.empty(regimes.shape)
    for session, type_index in enumerate(type_indices):
        burden = initial_burdens[session]
        for second, regime in enumerate(regimes[session]):
            burden = latent_step(burden, exposures[second][regime], parameters[type_index], rng)
            truth[session, second] = burden
    return truth


def reliability(probability, frequency):
    """Ten equal-width bins weighted by the number of forecast windows."""
    groups = np.minimum((probability * 10).astype(int), 9)
    points = [
        (float(probability[mask].mean()), float(frequency[mask].mean()), int(mask.sum()))
        for group in range(10) if (mask := groups == group).any()
    ]
    ece = sum(abs(pred - observed) * size for pred, observed, size in points) / len(probability)
    return points, ece


def score(prediction, truth):
    probabilities = np.array([item.state_probabilities for item in prediction])
    mean = np.array([item.mean for item in prediction])
    lower, upper = np.array([item.interval_90 for item in prediction]).T
    labels = np.searchsorted(STATE_EDGES, truth, side="right")
    outcomes = np.eye(3)[labels]
    true_probability = probabilities[np.arange(len(prediction))[None, :], labels]
    curves = [reliability(probabilities[:, index], outcomes[:, :, index].mean(axis=0))
              for index in range(3)]
    return {
        "brier": np.mean(np.sum((probabilities - outcomes) ** 2, axis=-1)),
        "log_loss": -np.log(np.maximum(true_probability, 1e-15)).mean(),
        "burden_mae": np.abs(mean - truth).mean(),
        "interval_90_coverage": np.mean((truth >= lower) & (truth <= upper)),
        "interval_90_mean_width": np.mean(upper - lower),
        "macro_ece": np.mean([ece for _, ece in curves]),
        "high_ece": curves[2][1],
    }, curves[2][0]


def benchmark(model, trace):
    predictor = UncertainPredictor(model)
    observations = tuple(dict.fromkeys(trace))
    builds = []
    for observation in observations:
        kernel = predictor.build_kernel(observation)
        for _ in range(5):
            start = perf_counter_ns()
            predictor.build_kernel(observation)
            builds.append((perf_counter_ns() - start) / 1e6)
    for observation in observations:
        belief = predictor.update(observation)
    summarize(belief)
    updates, summaries = [], []
    for _ in range(7):
        start = perf_counter_ns()
        for index in range(200):
            belief = predictor.update(observations[index % len(observations)])
        updates.append((perf_counter_ns() - start) / 200 / 1e3)
        start = perf_counter_ns()
        for _ in range(200):
            summarize(belief)
        summaries.append((perf_counter_ns() - start) / 200 / 1e3)
    return {
        "model": model,
        "kernel_build_ms": median(builds),
        "cached_update_us": median(updates),
        "summary_us": median(summaries),
        "kernel_payload_bytes": kernel.nbytes,
        "belief_payload_bytes": belief.nbytes * (kernel.shape[0] if kernel.ndim == 3 else 1),
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(out, predictions, curves):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
    colors = dict(zip(MODELS, ("#525760", "#ba7331", "#286d99", "#2c8a72")))
    names = dict(zip(MODELS, ("Fixed", "Redrawn type", "Persistent type", "Persistent motion")))
    for model in ("fixed", "persistent_type", "persistent_motion"):
        sequence = predictions[model]
        seconds = np.arange(1, len(sequence) + 1)
        lower, upper = np.array([item.interval_90 for item in sequence]).T
        axes[0].fill_between(seconds, lower, upper, color=colors[model], alpha=0.13)
        axes[0].plot(seconds, [item.mean for item in sequence], color=colors[model],
                     label=names[model])
    axes[0].axvspan(60, 120, color="black", alpha=0.04)
    axes[0].set(title="Mean and nominal 90% intervals", xlabel="Time (s)", ylabel="Burden",
                ylim=(0, 1))
    axes[0].legend(fontsize=8)

    for axis, world, title in zip(
        axes[1:], ("persistent_type", "persistent_motion"),
        ("Persistent recovery truth", "Persistent motion truth"),
    ):
        axis.plot([0, 1], [0, 1], "--", color="#888888", linewidth=1)
        for model in MODELS:
            x, y, _ = zip(*curves[world, model])
            axis.plot(x, y, "o-", markersize=3, color=colors[model], label=names[model])
        axis.set(title=title, xlabel="Predicted P(High)", ylabel="Observed High frequency",
                 xlim=(0, 1), ylim=(0, 1), aspect="equal")
    axes[2].legend(fontsize=7)
    figure.savefig(out / "predictive_intervals_and_calibration.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("results/estimation/uncertainty"))
    args = parser.parse_args()
    if args.sessions < 1:
        parser.error("--sessions must be positive")

    trace = evaluation_trace()
    predictions = forecast(trace)
    rows, curves = [], {}
    for world, seed in zip(DESIGN, np.random.SeedSequence(SEED).spawn(len(DESIGN))):
        truth = sample_truth(trace, world, args.sessions, np.random.default_rng(seed))
        for model, sequence in predictions.items():
            metrics, curves[world, model] = score(sequence, truth)
            rows.append({"world": world, "model": model, **metrics})
        print(f"Scored {world}: {args.sessions} independent sessions", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "scores.csv", rows)
    write_csv(args.output / "runtime.csv", [benchmark(model, trace) for model in MODELS])
    plot(args.output, predictions, curves)


if __name__ == "__main__":
    main()
