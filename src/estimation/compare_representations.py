"""Controlled comparison of motion-blind sickness belief discretizations."""

import argparse
import csv
from functools import lru_cache
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy.special import ndtr

from src.markov.dynamics import Exposure, drift
from src.markov.interface import burden_grid, initial_distribution, transition_kernel
from src.markov.public_parameters import MOTION_ONLY_PARAMS, SCENARIO_PARAMS
from src.markov.ran_prediction import MOTION_LEVELS, MOTION_WEIGHTS, RANObservation
from src.markov.transitions import STATE_CENTERS, STATE_EDGES, transition_matrix


RESOLUTIONS = (3, 4, 30, 60, 150, 300, 600)
FOUR_EDGES = np.array([0, 1 / 3, 1 / 2, 2 / 3, 1])
GOOD = RANObservation(0.0, 0.0)
POOR = RANObservation(0.8, 0.7)
MILD = RANObservation(0.4, 0.3)
RANK_TIE = 1e-12
RANK_HORIZON = 180


def centers_and_groups(bins):
    if bins == 3:
        return STATE_CENTERS, np.arange(3)
    if bins == 4:
        return (FOUR_EDGES[:-1] + FOUR_EDGES[1:]) / 2, np.array([0, 1, 1, 2])
    _, centers = burden_grid(bins)
    return centers, np.repeat(np.arange(3), bins // 3)


def four_state_kernel(exposure, params):
    centers, _ = centers_and_groups(4)
    means = np.array([center + drift(float(center), exposure, params) for center in centers])
    if params.noise_sd == 0:
        targets = np.searchsorted(FOUR_EDGES[1:-1], means, side="right")
        return np.eye(4)[targets]
    interior = ndtr((FOUR_EDGES[None, 1:-1] - means[:, None]) / params.noise_sd)
    kernel = np.diff(np.column_stack((np.zeros(4), interior, np.ones(4))), axis=1)
    return kernel / kernel.sum(axis=1, keepdims=True)


def mixed_kernel(bins, observation, params=SCENARIO_PARAMS):
    """Mix the same one-second, public motion-conditioned kernels for every grid."""
    kernel = np.zeros((bins, bins))
    for motion, weight in zip(MOTION_LEVELS, MOTION_WEIGHTS):
        exposure = Exposure(motion=motion, delay=observation.delay, expiry=observation.expiry)
        if bins == 3:
            component = transition_matrix(exposure, params)
        elif bins == 4:
            component = four_state_kernel(exposure, params)
        else:
            component = transition_kernel(exposure, params, n_bins=bins)
        kernel += weight * component
    return kernel


def scenarios():
    return {
        "Good": [GOOD] * 180,
        "Poor": [POOR] * 180,
        "Alternating": [GOOD, POOR] * 90,
        "Deterioration": [
            RANObservation(POOR.delay * fraction, POOR.expiry * fraction)
            for fraction in np.repeat(np.linspace(0, 1, 18), 10)
        ],
        "Impairment and recovery": [GOOD] * 60 + [POOR] * 60 + [GOOD] * 60,
        "Long mild": [MILD] * 900,
    }


def propagate(belief, kernel):
    updated = belief @ kernel
    return updated / updated.sum()


def simulate(bins, trace, params=SCENARIO_PARAMS):
    """Advance only through the supplied sequence of observed windows."""
    centers, groups = centers_and_groups(bins)
    projection = np.eye(3)[groups]
    belief = initial_distribution(n_bins=bins) if bins != 4 else np.eye(4)[0]
    row_error = 0.0
    mass_error = 0.0
    minimum = 1.0

    @lru_cache(maxsize=2)
    def kernel_for(observation):
        nonlocal row_error, minimum
        kernel = mixed_kernel(bins, observation, params)
        row_error = max(row_error, float(np.max(np.abs(kernel.sum(axis=1) - 1))))
        minimum = min(minimum, float(kernel.min()))
        return kernel

    output = np.empty((len(trace) + 1, 4))
    output[0, :3] = belief @ projection
    output[0, 3] = belief @ centers
    for second, observation in enumerate(trace, start=1):
        kernel = kernel_for(observation)
        updated = belief @ kernel
        mass = updated.sum()
        mass_error = max(mass_error, abs(float(mass) - 1))
        minimum = min(minimum, float(updated.min()))
        belief = updated / mass
        output[second, :3] = belief @ projection
        output[second, 3] = belief @ centers
    kernel_for.cache_clear()
    if not np.isfinite(output).all() or minimum < 0 or max(row_error, mass_error) > 1e-12:
        raise AssertionError("Comparison produced an invalid probability distribution")
    return output, (row_error, mass_error, minimum)


def ranking_agreement(predictions, reference):
    """Pairwise High-risk agreement, with ties counted as their own outcome."""
    agreements = []
    for left, right in combinations(reference, 2):
        duration = min(len(reference[left]), len(reference[right]), RANK_HORIZON + 1)
        predicted = predictions[left][1:duration, 2] - predictions[right][1:duration, 2]
        expected = reference[left][1:duration, 2] - reference[right][1:duration, 2]
        pred_order = np.where(np.abs(predicted) <= RANK_TIE, 0, np.sign(predicted))
        ref_order = np.where(np.abs(expected) <= RANK_TIE, 0, np.sign(expected))
        agreements.extend(pred_order == ref_order)
    return float(np.mean(agreements))


def benchmark(bins):
    build_times = []
    for observation in (GOOD, MILD, POOR):
        kernel = mixed_kernel(bins, observation)
        for _ in range(7):
            start = perf_counter_ns()
            mixed_kernel(bins, observation)
            build_times.append((perf_counter_ns() - start) / 1e6)
    belief = np.full(bins, 1 / bins)
    propagate(belief, kernel)
    update_times = []
    for _ in range(7):
        start = perf_counter_ns()
        for _ in range(200):
            belief = propagate(belief, kernel)
        update_times.append((perf_counter_ns() - start) / 200 / 1e3)
    return median(build_times), median(update_times), kernel.nbytes, belief.nbytes


def summarize(runs, checks):
    reference = runs[600]
    rows = []
    for bins, traces in runs.items():
        differences = [np.abs(values[1:] - reference[name][1:]) for name, values in traces.items()]
        build, update, kernel_bytes, belief_bytes = benchmark(bins)
        rows.append({
            "bins": bins,
            "high_mae": np.mean([error[:, 2].mean() for error in differences]),
            "high_max": max(error[:, 2].max() for error in differences),
            "state_l1_mean": np.mean([error[:, :3].sum(axis=1).mean() for error in differences]),
            "burden_mae": np.mean([error[:, 3].mean() for error in differences]),
            "pairwise_rank_agreement": ranking_agreement(traces, reference),
            "kernel_build_ms": build,
            "propagation_us": update,
            "kernel_bytes": kernel_bytes,
            "belief_bytes": belief_bytes,
            "max_row_sum_error": max(check[0] for check in checks[bins]),
            "max_pre_normalization_mass_error": max(check[1] for check in checks[bins]),
            "minimum_probability": min(check[2] for check in checks[bins]),
        })
    return rows


def plot_results(out, runs, rows):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    colors = dict(zip(RESOLUTIONS, ("#aa4422", "#d88b24", "#8157a4", "#a75b8f",
                                      "#439b9a", "#22649a", "#222222")))
    figure, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axis, name in zip(axes.flat, runs[600]):
        for bins, traces in runs.items():
            axis.plot(traces[name][:, 2], label=str(bins), color=colors[bins],
                      linestyle="--" if bins == 600 else "-", linewidth=1.4)
        axis.set(title=name, xlabel="Time (s)", ylabel="P(High)", ylim=(-0.03, 1.03))
        axis.grid(alpha=0.2)
    axes.flat[0].legend(title="Internal states", ncols=2, fontsize=8)
    figure.savefig(out / "high_trajectories.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    for key, label in (("high_mae", "High mean absolute error"), ("high_max", "High maximum error"),
                       ("state_l1_mean", "Mean three-state L1 error"), ("burden_mae", "Mean burden error")):
        axis.plot(RESOLUTIONS[:-1], [row[key] for row in rows[:-1]], marker="o", label=label)
    axis.set(xscale="log", yscale="log", xticks=RESOLUTIONS[:-1],
             xticklabels=RESOLUTIONS[:-1], xlabel="Internal states", ylabel="Error versus 600 bins")
    axis.grid(alpha=0.2)
    axis.legend()
    figure.savefig(out / "resolution_error.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    axes[0].plot(RESOLUTIONS, [row["kernel_build_ms"] * 1000 for row in rows],
                 marker="o", label="Build mixed kernel")
    axes[0].plot(RESOLUTIONS, [row["propagation_us"] for row in rows],
                 marker="s", label="Propagate with existing kernel")
    axes[0].set(ylabel="Median time (µs)")
    axes[0].legend()
    axes[1].plot(RESOLUTIONS, [row["kernel_bytes"] / 1024 for row in rows],
                 marker="o", label="One kernel")
    axes[1].plot(RESOLUTIONS, [row["belief_bytes"] / 1024 for row in rows],
                 marker="s", label="One belief")
    axes[1].set(ylabel="Dense float64 storage (KiB)")
    axes[1].legend()
    for axis in axes:
        axis.set(xscale="log", yscale="log", xticks=RESOLUTIONS, xticklabels=RESOLUTIONS,
                 xlabel="Internal states")
        axis.grid(alpha=0.2)
    figure.savefig(out / "resolution_cost.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/estimation/state_comparison"))
    args = parser.parse_args()
    traces = scenarios()
    runs, checks = {}, {}
    for bins in RESOLUTIONS:
        runs[bins], checks[bins] = {}, []
        for name, trace in traces.items():
            outputs, check = simulate(bins, trace)
            runs[bins][name] = outputs
            checks[bins].append(check)
        good, _ = simulate(bins, [GOOD] * 180, MOTION_ONLY_PARAMS)
        poor, _ = simulate(bins, [POOR] * 180, MOTION_ONLY_PARAMS)
        np.testing.assert_array_equal(good, poor)
        print(f"{bins} states: zero-network-effect control passed", flush=True)

    fine = mixed_kernel(600, MILD)
    projection = np.eye(3)[centers_and_groups(600)[1]]
    mild_to_high = (fine @ projection)[200:400, 2]
    print("Within-Mild next-High probability range:", mild_to_high.min(), mild_to_high.max())
    for name in ("Impairment and recovery", "Long mild"):
        higher, _ = simulate(1200, traces[name])
        error = np.abs(higher - runs[600][name])
        print(f"{name}: 600 vs 1200 max High error {error[:, 2].max():.6g}, "
              f"max state L1 {error[:, :3].sum(axis=1).max():.6g}")

    rows = summarize(runs, checks)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "aggregate.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_results(args.output, runs, rows)
    for name in runs[600]:
        print(name)
        for bins in RESOLUTIONS:
            values = runs[bins][name]
            high_error = np.max(np.abs(values[:, 2] - runs[600][name][:, 2]))
            print(f"  {bins:4}: final {values[-1, :3].round(6)}, mean burden {values[-1, 3]:.6f}, "
                  f"peak High {values[:, 2].max():.6f}, max High error {high_error:.6f}")


if __name__ == "__main__":
    main()
