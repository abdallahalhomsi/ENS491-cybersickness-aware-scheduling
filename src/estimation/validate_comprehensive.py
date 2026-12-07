"""Offline validation of the selected prediction-only RAN estimator."""

import argparse
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from src.markov.interface import burden_grid, initial_distribution
from src.markov.public_parameters import SCENARIO_PARAMS
from src.markov.ran_prediction import MOTION_WEIGHTS, RANObservation
from src.markov.transitions import STATE_EDGES

from .alternative_belief import startup_priors
from .compare_alternatives import comparable, grid_rollout, numerical_metrics
from .compare_representations import GOOD, MILD, POOR, mixed_kernel, propagate, simulate
from .ran_belief import RANBeliefEstimator
from .uncertain_belief import summarize
from .validate_uncertainty import reliability, sample_truth, write_csv


NETWORK_SEEDS = (8101, 8102, 8103)
PATTERNS = ("stable", "moderate", "severe", "sudden", "intermittent", "recovery")
SESSIONS_PER_HISTORY = 12
BOOTSTRAPS = 800
DELAY_REFERENCE_MS = 50.0  # Explicit experimental setting, not an interface decision.
OUT = Path("results/estimation/comprehensive_validation")
METRICS = ("brier", "log_loss", "burden_mae", "burden_rmse", "high_brier",
           "high_log_loss", "coverage_90", "mean_width_90")


@dataclass(frozen=True)
class History:
    seed: int
    pattern: str
    repetition: int
    windows: tuple[RANObservation, ...]


def network_histories():
    """Generate distinct public traces using independently spawned streams."""
    histories = []
    for seed in NETWORK_SEEDS:
        for index, stream in enumerate(np.random.SeedSequence(seed).spawn(2 * len(PATTERNS))):
            pattern = PATTERNS[index // 2]
            rng = np.random.default_rng(stream)
            duration = int(rng.choice((90, 120, 180, 240)))
            points = np.arange(duration)
            if pattern == "stable":
                intensity = np.full(duration, 0.05)
            elif pattern == "moderate":
                intensity = np.full(duration, 0.5)
            elif pattern == "severe":
                intensity = np.full(duration, 0.9)
            elif pattern == "sudden":
                intensity = np.where(points < int(rng.uniform(.25, .55) * duration), .06, .9)
            elif pattern == "intermittent":
                period = int(rng.integers(12, 29))
                intensity = np.where(points % period < period // 2, .12, .85)
            else:
                intensity = np.where(points < duration // 3, .1,
                                     np.where(points < 2 * duration // 3, .85, .08))
            offsets = rng.uniform(-.065, .065, size=((duration + 11) // 12, 2))
            nudge = offsets[points // 12]
            windows = tuple(RANObservation(float(delay), float(expiry)) for delay, expiry in np.clip(
                np.column_stack((.9 * intensity, .78 * intensity)) + nudge, 0, 1
            ))
            histories.append(History(seed, pattern, index % 2, windows))
    return histories


def truth_worlds():
    base = (SCENARIO_PARAMS,)
    diverse = tuple(replace(SCENARIO_PARAMS, recovery_base=value) for value in (.0032, .0048))
    shifted_noise = (replace(SCENARIO_PARAMS, noise_sd=.018),)
    joint = tuple(replace(params, noise_sd=.018) for params in diverse)
    mild = startup_priors()["some_mild"]
    shifted_motion = (.15, .50, .35)
    return {
        "matched": (base, (1,), None, MOTION_WEIGHTS),
        "motion_shift": (base, (1,), None, shifted_motion),
        "recovery_variability": (diverse, (.5, .5), None, MOTION_WEIGHTS),
        "higher_noise": (shifted_noise, (1,), None, MOTION_WEIGHTS),
        "initial_mild": (base, (1,), mild, MOTION_WEIGHTS),
        "joint_shift": (joint, (.5, .5), mild, shifted_motion),
    }


def arrays_from_summary(summaries):
    probabilities = np.array([row.state_probabilities for row in summaries])
    mean = np.array([row.mean for row in summaries])
    interval = np.array([row.interval_90 for row in summaries])
    return probabilities, mean, interval


def session_scores(forecast, truth):
    """Time-average losses within each session before any resampling."""
    probabilities, mean, interval = forecast
    labels = np.searchsorted(STATE_EDGES, truth, side="right")
    actual = np.eye(3)[labels]
    actual_probabilities = probabilities[np.arange(truth.shape[1]), labels]
    high = probabilities[:, 2]
    high_actual = labels == 2
    high_target_probability = np.where(high_actual, high, 1 - high)
    lower, upper = interval.T
    losses = np.stack(np.broadcast_arrays(
        np.square(probabilities - actual).sum(axis=-1),
        -np.log(np.maximum(actual_probabilities, 1e-15)),
        np.abs(mean - truth),
        np.square(mean - truth),
        np.square(high - high_actual),
        -np.log(np.maximum(high_target_probability, 1e-15)),
        (truth >= lower) & (truth <= upper),
        upper - lower,
    ), axis=-1)
    return losses.mean(axis=1)


def bootstrap_indices(histories, sessions, *, draws=BOOTSTRAPS):
    """Resample histories within patterns and sessions within selected histories."""
    rng = np.random.default_rng(8812)
    strata = [np.flatnonzero([h.pattern == pattern for h in histories]) for pattern in PATTERNS]
    selected = np.concatenate(
        [rng.choice(stratum, (draws, len(stratum))) for stratum in strata if len(stratum)], axis=1
    )
    return selected[:, :, None] * sessions + rng.integers(
        sessions, size=(draws, len(histories), sessions)
    )


def score_rows(world, values, indices):
    """Paired intervals use the identical histories and sessions for both models."""
    reduced = []
    for samples in values:
        point = samples.mean(axis=0)
        bootstrap = samples[indices].mean(axis=(1, 2))
        point[3] = np.sqrt(point[3])
        bootstrap[:, 3] = np.sqrt(bootstrap[:, 3])
        reduced.append((point, bootstrap))
    (model_point, model_draws), (prior_point, prior_draws) = reduced
    for name, point, draws in (
        ("ran_300", model_point, model_draws),
        ("uniform_population", prior_point, prior_draws),
        ("paired_ran_minus_uniform", model_point - prior_point, model_draws - prior_draws),
    ):
        lower, upper = np.quantile(draws, [.025, .975], axis=0)
        for metric, estimate, lo, hi in zip(METRICS, point, lower, upper):
            yield {"world": world, "model": name, "metric": metric,
                   "estimate": estimate, "ci_low": lo, "ci_high": hi}


def calibration_rows(world, forecasts, truth_paths):
    for model in ("ran_300", "uniform_population"):
        probabilities = np.concatenate([
            np.broadcast_to(forecast[model][0], truth.shape + (3,)).reshape(-1, 3)
            for forecast, truth in zip(forecasts, truth_paths)
        ])
        labels = np.searchsorted(STATE_EDGES, np.concatenate([truth.ravel() for truth in truth_paths]),
                                 side="right")
        for index, severity in enumerate(("comfortable", "mild", "high")):
            points, ece = reliability(probabilities[:, index], labels == index)
            for predicted, observed, count in points:
                yield {"world": world, "model": model, "severity": severity, "predicted": predicted,
                       "observed": observed, "windows": count, "ece": ece}


def validate_worlds(histories, forecasts, out):
    scores, conditions, calibration, examples = [], [], [], {}
    indices = bootstrap_indices(histories, SESSIONS_PER_HISTORY)
    for world, (params, weights, initial, motion) in truth_worlds().items():
        truth_paths = [
            sample_truth(
                history.windows, world, SESSIONS_PER_HISTORY,
                np.random.default_rng(np.random.SeedSequence([history.seed, index, 8128])),
                design={world: (params, weights, 0.0)},
                initial_belief=initial, motion_weights=motion,
            )
            for index, history in enumerate(histories)
        ]
        losses = np.array([
            [session_scores(forecast[model], truth) for forecast, truth in zip(forecasts, truth_paths)]
            for model in ("ran_300", "uniform_population")
        ])
        scores.extend(score_rows(world, losses.reshape(2, -1, len(METRICS)), indices))
        for pattern in PATTERNS:
            mask = np.array([h.pattern == pattern for h in histories])
            values = losses[0, mask].mean(axis=(0, 1))
            values[3] = np.sqrt(values[3])
            conditions.append({"world": world, "condition": pattern,
                               "histories": int(mask.sum()), **dict(zip(METRICS, values))})
        calibration.extend(calibration_rows(world, forecasts, truth_paths))
        if world in ("matched", "joint_shift"):
            index = next(i for i, history in enumerate(histories) if history.pattern == "recovery")
            examples[world] = forecasts[index]["ran_300"], truth_paths[index][0]
        print(f"Scored {world}: {len(histories)} histories", flush=True)
    write_csv(out / "scores.csv", scores)
    write_csv(out / "conditions.csv", conditions)
    write_csv(out / "calibration.csv", calibration)
    return scores, calibration, examples


def forecast_histories(histories, out):
    starts = {bins: initial_distribution(n_bins=bins) for bins in (150, 300, 600)}
    # A 300-bin startup center is exactly on a 600-bin edge. Give its two
    # children equal mass so the numerical reference starts at the same mean.
    starts[600] = np.repeat(starts[300] / 2, 2)
    paths = {bins: {} for bins in starts}
    forecasts = []
    fixed_prior = summarize(np.full(300, 1 / 300))
    for index, history in enumerate(histories):
        for bins, initial in starts.items():
            kernels = {obs: mixed_kernel(bins, obs) for obs in dict.fromkeys(history.windows)}
            path = grid_rollout(history.windows, initial, kernels)
            paths[bins][index] = comparable(path)
            if bins == 300:
                forecasts.append({
                    "ran_300": arrays_from_summary([summarize(belief) for belief in path[1:]]),
                    "uniform_population": arrays_from_summary([fixed_prior] * len(history.windows)),
                })
                if index % 6 == 0:
                    verify_production_replay(history.windows[:4], path[1:5])
        if (index + 1) % 6 == 0:
            print(f"Numerical comparison: {index + 1}/{len(histories)} histories", flush=True)

    long_trace = [MILD, POOR, GOOD] * 400
    numerical = []
    for bins in starts:
        _, (row_error, mass_error, minimum) = simulate(bins, long_trace)
        numerical.append({
            "bins": bins, **numerical_metrics(paths[bins], paths[600]),
            "long_windows": len(long_trace), "long_max_kernel_row_sum_error": row_error,
            "long_max_pre_normalization_mass_error": mass_error, "long_min_probability": minimum,
        })
    write_csv(out / "numerical.csv", numerical)
    return forecasts


def verify_production_replay(windows, expected):
    """Drive the production API with raw telemetry units and compare full beliefs."""
    estimator = RANBeliefEstimator(delay_reference_ms=DELAY_REFERENCE_MS)
    estimator.initialize_user("verification-session", timestamp_s=0)
    if len(windows) != len(expected):
        raise ValueError('Replay length mismatch')
    for second, (observation, belief) in enumerate(zip(windows, expected), start=1):
        estimator.update_user(
            "verification-session", timestamp_s=second,
            delay_ms=observation.delay * DELAY_REFERENCE_MS,
            deadline_expiry_ratio=observation.expiry,
        )
        np.testing.assert_allclose(
            estimator.get_belief("verification-session"), belief, atol=1e-12, rtol=0
        )


def runtime_rows(histories):
    """Measure a proposed exact-key shared cache in an offline Python replay."""
    capacity = 16
    for bins in (150, 300):
        for observation in (GOOD, MILD, POOR):
            warm = mixed_kernel(bins, observation)
        belief = initial_distribution(n_bins=bins)
        build = []
        for exposure in (GOOD, MILD, POOR):
            for _ in range(5):
                start = perf_counter_ns()
                mixed_kernel(bins, exposure)
                build.append((perf_counter_ns() - start) / 1e6)
        update = []
        for _ in range(7):
            start = perf_counter_ns()
            for _ in range(200):
                belief = propagate(belief, warm)
            update.append((perf_counter_ns() - start) / 200 / 1000)

        for users in (1, 8, 32):
            history_indices = np.linspace(0, len(histories) - 1, users, dtype=int)
            windows = [[histories[index].windows[t] for index in history_indices]
                       for t in (0, 1, 12, 13, 24, 25)]
            elapsed = []
            for _ in range(3):
                cache = OrderedDict()
                beliefs = [initial_distribution(n_bins=bins) for _ in range(users)]
                hits = 0
                start = perf_counter_ns()
                for slot in windows:
                    for index, exposure in enumerate(slot):
                        if exposure in cache:
                            hits += 1
                            cache.move_to_end(exposure)
                        else:
                            cache[exposure] = mixed_kernel(bins, exposure)
                            if len(cache) > capacity:
                                cache.popitem(last=False)
                        beliefs[index] = propagate(beliefs[index], cache[exposure])
                elapsed.append((perf_counter_ns() - start) / len(windows) / 1e6)
            yield {
                "bins": bins, "users": users, "cache_capacity": capacity,
                "median_uncached_kernel_ms": median(build), "median_cached_update_us": median(update),
                "median_batch_window_ms": median(elapsed), "cache_hit_ratio": hits / (users * len(windows)),
                "bytes_per_kernel": 8 * bins ** 2, "bytes_per_belief": 8 * bins,
                "max_numeric_payload_bytes_at_capacity": 8 * (capacity * bins ** 2 + users * bins),
            }


def plot_validation(out, scores, calibration, examples):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    colors = {"matched": "#2a7295", "joint_shift": "#af5939"}
    names = {"matched": "Matched", "joint_shift": "Joint shift"}
    for axis, (world, (forecast, truth)) in zip(axes[0], examples.items()):
        _, mean, interval = forecast
        time = np.arange(1, len(mean) + 1)
        axis.fill_between(time, *interval.T, alpha=.22, color=colors[world], label="90% interval")
        axis.plot(time, mean, color=colors[world], label="Estimated mean")
        axis.plot(time, truth, color="#292c30", linewidth=.8, label="Simulated burden")
        axis.axhline(2 / 3, color="#6e7377", linestyle=":", linewidth=.9)
        axis.set(title=f"{names[world]} recovery trace", xlabel="Time (s)", ylabel="Burden", ylim=(0, 1))
        axis.legend(fontsize=8)
    axis = axes[1, 0]
    axis.plot([0, 1], [0, 1], "--", color="#717579", linewidth=1)
    for world, color in colors.items():
        points = [row for row in calibration if row["world"] == world
                  and row["model"] == "ran_300" and row["severity"] == "high"]
        axis.plot([row["predicted"] for row in points], [row["observed"] for row in points],
                  "o-", color=color, markersize=4, label=names[world])
    axis.set(title="High-state reliability", xlabel="Predicted P(High)",
             ylabel="Observed High frequency", xlim=(0, 1), ylim=(0, 1))
    axis.legend(fontsize=8)
    axis = axes[1, 1]
    rows = [row for row in scores if row["model"] == "ran_300" and row["metric"] == "coverage_90"]
    for index, row in enumerate(rows):
        point = row["estimate"]
        axis.hlines(index, row["ci_low"], row["ci_high"], color="#286b87")
        axis.plot(point, index, "o", color="#286b87")
    axis.axvline(.9, color="#717579", linestyle="--", linewidth=1)
    axis.set(title="90% interval coverage and bootstrap CI", xlabel="Coverage",
             yticks=range(len(rows)), yticklabels=[row["world"].replace("_", " ") for row in rows])
    axis.invert_yaxis()
    figure.savefig(out / "belief_calibration_coverage.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--no-plots", action="store_true", help="Generate only CSV outputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    histories = network_histories()
    print(f"{len(histories)} histories, {sum(len(h.windows) for h in histories)} distinct history windows",
          flush=True)
    forecasts = forecast_histories(histories, args.output)
    scores, calibration, examples = validate_worlds(histories, forecasts, args.output)
    write_csv(args.output / "runtime.csv", list(runtime_rows(histories)))
    if not args.no_plots:
        plot_validation(args.output, scores, calibration, examples)


if __name__ == "__main__":
    main()
