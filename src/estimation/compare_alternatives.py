"""Offline comparison of startup priors and forward prediction formulations."""

from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from src.markov.interface import burden_grid
from src.markov.public_parameters import SCENARIO_PARAMS
from src.markov.ran_prediction import MOTION_WEIGHTS

from .alternative_belief import ParticlePredictor, startup_priors
from .compare_representations import GOOD, MILD, POOR, mixed_kernel, propagate, ranking_agreement
from .uncertain_belief import summarize
from .validate_uncertainty import evaluation_trace, sample_truth, score, write_csv


COUNTS = (256, 1024, 4096)
SEEDS = range(491, 499)
SESSIONS = 500
OUT = Path("results/estimation/alternative_formulations")
CHECKPOINTS = (0, 30, 60, 120, 180)
HIGH_DIFFERENCE = 0.01


def traces():
    return {
        "good": [GOOD] * 180,
        "mild": [MILD] * 180,
        "poor": [POOR] * 180,
        "impairment": evaluation_trace(),
    }


def grid_rollout(trace, prior, kernels):
    belief = prior.copy()
    path = [belief]
    for observation in trace:
        belief = propagate(belief, kernels[observation])
        path.append(belief)
    return np.asarray(path)


def particle_rollout(trace, prior, count, seed):
    predictor = ParticlePredictor(count, seed=seed, initial_belief=prior)
    return np.asarray([prior, *(predictor.update(observation) for observation in trace)])


def comparable(path):
    """Three aggregated state probabilities and the midpoint burden mean."""
    bins = path.shape[1]
    _, centers = burden_grid(bins)
    return np.column_stack((path.reshape(len(path), 3, bins // 3).sum(axis=2), path @ centers))


def initialization_rows(paths, reference):
    rows = []
    for prior, by_trace in paths.items():
        values = {name: comparable(path) for name, path in by_trace.items()}
        agreement = ranking_agreement(values, reference)
        for name, path in by_trace.items():
            error = np.abs(values[name][:, 2] - reference[name][:, 2])
            above = np.flatnonzero(error > HIGH_DIFFERENCE)
            for second in CHECKPOINTS:
                summary = summarize(path[second])
                rows.append({
                    "prior": prior, "trace": name, "second": second,
                    "high": summary.state_probabilities[-1],
                    "high_abs_difference": error[second],
                    "mean": summary.mean,
                    "mean_difference": summary.mean - reference[name][second, 3],
                    "sd": summary.standard_deviation, "entropy": summary.entropy_nats,
                    "q05": summary.quantiles[0], "q50": summary.quantiles[1],
                    "q95": summary.quantiles[2],
                    "max_high_abs_difference": error.max(),
                    "last_second_high_difference_above_0_01": int(above[-1]) if len(above) else "",
                    "rank_agreement": agreement,
                })
    return rows


def numerical_metrics(paths, reference):
    errors = [np.abs(path[1:] - reference[name][1:]) for name, path in paths.items()]
    return {
        "state_l1_mean": np.mean([error[:, :3].sum(axis=1).mean() for error in errors]),
        "high_mae": np.mean([error[:, 2].mean() for error in errors]),
        "high_max_error": max(error[:, 2].max() for error in errors),
        "burden_mae": np.mean([error[:, 3].mean() for error in errors]),
        "rank_agreement": ranking_agreement(paths, reference),
    }


def benchmark(update, *, repeats=7):
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        for index in range(180):
            update((GOOD, MILD, POOR)[index % 3])
        times.append((perf_counter_ns() - start) / 180 / 1000)
    return median(times)


def numerical_rows(grid, particle_paths, prior, kernels):
    for bins in (300, 600):
        build = []
        for exposure in (GOOD, MILD, POOR):
            for _ in range(5):
                start = perf_counter_ns()
                mixed_kernel(bins, exposure)
                build.append((perf_counter_ns() - start) / 1e6)
        belief = prior.copy() if bins == 300 else np.repeat(prior / 2, 2)

        def update(observation):
            nonlocal belief
            belief = propagate(belief, kernels[bins][observation])

        yield {
            "model": f"grid_{bins}", **numerical_metrics(grid[bins], grid[600]),
            "high_mae_vs_300": numerical_metrics(grid[bins], grid[300])["high_mae"],
            "rank_agreement_vs_300": ranking_agreement(grid[bins], grid[300]),
            "high_mae_sd_across_seeds": 0, "rank_agreement_sd_across_seeds": 0,
            "cached_or_particle_update_us": benchmark(update), "kernel_build_ms": median(build),
            "state_bytes": belief.nbytes, "kernel_bytes_per_observation": 8 * bins ** 2,
        }
    for count, paths in particle_paths.items():
        runs = [{name: comparable(path) for name, path in run.items()} for run in paths]
        metrics = [numerical_metrics(run, grid[600]) for run in runs]
        integration_metrics = [numerical_metrics(run, grid[300]) for run in runs]
        predictor = ParticlePredictor(count, seed=SEEDS[0], initial_belief=prior)
        yield {
            "model": f"particle_{count}",
            **{key: np.mean([row[key] for row in metrics]) for key in metrics[0]},
            "high_mae_vs_300": np.mean([row["high_mae"] for row in integration_metrics]),
            "rank_agreement_vs_300": np.mean([row["rank_agreement"] for row in integration_metrics]),
            "high_mae_sd_across_seeds": np.std([row["high_mae"] for row in metrics], ddof=1),
            "rank_agreement_sd_across_seeds": np.std([row["rank_agreement"] for row in metrics], ddof=1),
            "cached_or_particle_update_us": benchmark(predictor.update), "kernel_build_ms": 0,
            "state_bytes": predictor.state_bytes, "kernel_bytes_per_observation": 0,
        }


def robustness_rows(trace, paths, particles, priors):
    configs = {
        "matched": (SCENARIO_PARAMS, None, MOTION_WEIGHTS),
        "initial_mild": (SCENARIO_PARAMS, priors["some_mild"], MOTION_WEIGHTS),
        "higher_motion": (SCENARIO_PARAMS, None, (0.15, 0.50, 0.35)),
        "slower_recovery": (replace(SCENARIO_PARAMS, recovery_base=0.0032), None, MOTION_WEIGHTS),
        "higher_noise": (replace(SCENARIO_PARAMS, noise_sd=0.018), None, MOTION_WEIGHTS),
    }
    predictions = {
        f"grid_{name}": [[summarize(belief) for belief in path["impairment"][1:]]]
        for name, path in paths.items()
    }
    predictions["particle_4096"] = [
        [summarize(belief) for belief in run["impairment"][1:]] for run in particles
    ]
    for world, (params, initial, motion_weights) in configs.items():
        truth = sample_truth(
            trace, world, SESSIONS, np.random.default_rng(4206),
            design={world: ((params,), (1,), 0.0)}, initial_belief=initial,
            motion_weights=motion_weights,
        )
        for model, rollouts in predictions.items():
            metrics = [score(prediction, truth)[0] for prediction in rollouts]
            yield {
                "world": world, "model": model,
                **{key: np.mean([row[key] for row in metrics]) for key in metrics[0]},
                "log_loss_seed_sd": np.std([row["log_loss"] for row in metrics], ddof=1)
                if len(metrics) > 1 else 0,
            }


def main():
    windows = traces()
    priors = startup_priors()
    prior = priors["baseline"]
    kernels = {
        bins: {exposure: mixed_kernel(bins, exposure) for exposure in (GOOD, MILD, POOR)}
        for bins in (300, 600)
    }
    grids = {
        name: {trace: grid_rollout(values, start, kernels[300]) for trace, values in windows.items()}
        for name, start in priors.items()
    }
    grid = {
        300: {name: comparable(path) for name, path in grids["baseline"].items()},
        600: {
            name: comparable(grid_rollout(trace, np.repeat(prior / 2, 2), kernels[600]))
            for name, trace in windows.items()
        },
    }
    particle_paths = {
        count: [
            {
                name: particle_rollout(trace, prior, count, np.random.SeedSequence([seed, index]))
                for index, (name, trace) in enumerate(windows.items())
            } for seed in SEEDS
        ] for count in COUNTS
    }

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "initialization.csv", initialization_rows(grids, grid[300]))
    write_csv(OUT / "numerical.csv", list(numerical_rows(grid, particle_paths, prior, kernels)))
    write_csv(OUT / "robustness.csv", list(robustness_rows(
        windows["impairment"], grids, particle_paths[4096], priors,
    )))
    print(f"Wrote startup, numerical, and robustness comparisons to {OUT}")


if __name__ == "__main__":
    main()
