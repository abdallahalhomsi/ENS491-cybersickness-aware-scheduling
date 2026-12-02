"""Offline Questset evaluation of Irmak et al. (2023), DOI 10.1007/s00422-023-00959-8."""
import argparse
from html import escape
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results/svc_baseline"
POSE = ["time", *["HeadPos" + c for c in "XYZ"],
        *["HeadOrientation" + c for c in "XYZW"]]
ACCEL = ["1min_acceleration_" + name for name in ("mean", "std", "p95")]
GRAVITY = np.array([0., 0., -9.81])
# Oculus X right, Y up, Z back -> paper X right, Y forward, Z up.
BASIS = Rotation.from_matrix([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
# Table 1, rows tau_lp, K_ac, K_gc, each listed horizontal then vertical.
PARAMETERS = {
    "sickness": ((15., 5.13), (1.2, .78), (3.26, 5.88)),
    "untuned": ((5., 5.), (1., 1.), (5., 5.)),
    "perception": ((1.23, 1.23), (.005, .005), (1.88, 1.88)),
}
TAU_CANAL = 5.7
K_OMEGA = 2.28
WINDOWS = (60, 180, 300)
MODELS = {
    "B0": [], "B1": ["game_name"], "B2": ACCEL, "B3": ["accumulated"],
    "B4": ["game_name", "accumulated"], "B5": ACCEL + ["accumulated"],
    "B6": ["game_name", *ACCEL, "accumulated"],
}


def cross(a, b):
    ax, ay, az = a.T
    bx, by, bz = b.T
    return np.stack((ay*bz - az*by, az*bx - ax*bz, ax*by - ay*bx), axis=1)


def simulate(gif, omega, gravity_initial, dt, tuning, acceleration_conflict=None):
    """Vectorized RK4 on a common sample index with independent session steps.

    Arrays are indexed by time, session, then axis. Each canal is realized
    as input minus its low-pass state. Figure 1's feedback loop is solved
    algebraically at every RK stage. The internal GIF integrators can be
    combined into one state because only their sum feeds the observer.
    """
    tau, ka, kg = np.array([[h, h, v] for h, v in PARAMETERS[tuning]])
    state = np.zeros((gif.shape[1], 5, 3))
    state[:, 2:] = gravity_initial[:, None, :]
    conflict = np.empty_like(gif)
    rot_estimate = np.empty_like(omega)

    def angular(y, w):
        sensed = w - y[:, 0]
        estimate = K_OMEGA / (1 + K_OMEGA) * (sensed + y[:, 1])
        return sensed, estimate

    def rhs(y, f, w):
        sensed, estimated = angular(y, w)
        sensed_lp, expected_lp, sensed_g, expected_g, internal_f = y.transpose(1, 0, 2)
        delta_g = sensed_g - expected_g
        delta_a = f - internal_f - delta_g
        return np.stack((
            sensed / TAU_CANAL,
            (estimated - expected_lp) / TAU_CANAL,
            (f - sensed_g) / tau - cross(sensed, sensed_g),
            (internal_f - expected_g) / tau - cross(estimated, expected_g),
            ka * delta_a + kg * delta_g,
        ), axis=1)

    step = np.asarray(dt).reshape(-1, 1, 1)
    for i in range(len(gif) - 1):
        conflict[i] = state[:, 2] - state[:, 3]
        if acceleration_conflict is not None:
            acceleration_conflict[i] = gif[i] - state[:, 4] - conflict[i]
        rot_estimate[i] = angular(state, omega[i])[1]
        f_mid = (gif[i] + gif[i+1]) / 2
        w_mid = (omega[i] + omega[i+1]) / 2
        k1 = rhs(state, gif[i], omega[i])
        k2 = rhs(state + step*k1/2, f_mid, w_mid)
        k3 = rhs(state + step*k2/2, f_mid, w_mid)
        k4 = rhs(state + step*k3, gif[i+1], omega[i+1])
        state += step * (k1 + 2*k2 + 2*k3 + k4) / 6
    conflict[-1] = state[:, 2] - state[:, 3]
    if acceleration_conflict is not None:
        acceleration_conflict[-1] = gif[-1] - state[:, 4] - conflict[-1]
    rot_estimate[-1] = angular(state, omega[-1])[1]
    if not np.isfinite(conflict).all():
        raise ValueError("Nonfinite SVM output")
    return conflict, rot_estimate


def pose_inputs(time, position, quaternion, duration, bandwidth):
    """Differentiate on a uniform evaluation grid after time-aware interpolation.

    Filter position using a Gaussian with the stated amplitude -3 dB point.
    Linear boundary extension avoids turning constant velocity into acceleration.
    Derivative estimates near the endpoints remain less reliable.
    The gyro proxy uses central relative rotations and the same smoothing scale.
    """
    grid = np.linspace(time[0], time[-1], round(duration / .01) + 1)
    dt = grid[1] - grid[0]
    sampled_position = CubicSpline(time, BASIS.apply(position))(grid)
    sigma = np.sqrt(np.log(2)) / (2 * np.pi * bandwidth * dt)
    pad = int(np.ceil(4 * sigma)) + 2
    offsets = np.arange(1, pad + 1)[:, None]
    left = sampled_position[0] - offsets[::-1]*(sampled_position[1] - sampled_position[0])
    right = sampled_position[-1] + offsets*(sampled_position[-1] - sampled_position[-2])
    smooth_position = gaussian_filter1d(
        np.vstack((left, sampled_position, right)), sigma, axis=0)[pad:-pad]
    acceleration = np.gradient(np.gradient(smooth_position, dt, axis=0, edge_order=2),
                               dt, axis=0, edge_order=2)
    quaternion = quaternion / np.linalg.norm(quaternion, axis=1, keepdims=True)
    flips = np.sum(quaternion[1:] * quaternion[:-1], axis=1) < 0
    quaternion[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    rotations = BASIS * Slerp(time, Rotation.from_quat(quaternion))(grid) * BASIS.inv()
    interval_rotvec = (rotations[:-1].inv() * rotations[1:]).as_rotvec() / dt
    omega = np.vstack((interval_rotvec[0],
                       (interval_rotvec[:-1] + interval_rotvec[1:]) / 2,
                       interval_rotvec[-1]))
    omega = gaussian_filter1d(omega, sigma, axis=0, mode="nearest")
    gif = rotations.inv().apply(GRAVITY - acceleration)
    return gif, omega, rotations[0].inv().apply(GRAVITY), dt, acceleration


def validate():
    """Run independent closed-form and kinematic checks before session scoring."""
    t = np.linspace(0, 80, 8001)
    dt = t[1] - t[0]
    zero = np.zeros((len(t), 1, 3))
    tilted = Rotation.from_rotvec([.35, -.25, 0.]).inv().apply(GRAVITY)
    stationary = np.stack([GRAVITY, tilted])
    gif = np.broadcast_to(stationary, (len(t), 2, 3))
    conflict, _ = simulate(gif, np.repeat(zero, 2, axis=1), stationary, dt, "sickness")
    equilibrium_error = np.abs(conflict).max()
    assert equilibrium_error < 1e-12
    jittered = np.linspace(0, 6, 361) + .001 * np.sin(np.arange(361))
    q = Rotation.identity(len(jittered)).as_quat()
    q[1::2] *= -1
    constant_v = np.column_stack([.5*jittered, 0*jittered, 0*jittered])
    force, spin, initial, step, _ = pose_inputs(jittered, constant_v, q, 6, 6)
    c, _ = simulate(force[:, None], spin[:, None], initial[None], step, "sickness")
    velocity_error = np.max(np.abs(force[100:-100] - GRAVITY))
    assert velocity_error < 1e-8 and np.max(np.abs(c)) < .01

    # A 0.2 Hz sinusoid tests magnitude and phase on both parameter axes.
    frequency = .2
    s = 2j*np.pi*frequency
    wave = np.exp(s*t).imag
    gif = np.broadcast_to(GRAVITY, (len(t), 2, 3)).copy()
    gif[:, 0, 0] += wave
    gif[:, 1, 2] += wave
    tf_errors = []
    acceleration_errors = []
    for tuning, (tau, ka, kg) in PARAMETERS.items():
        acceleration = np.empty_like(gif)
        y, _ = simulate(gif, np.repeat(zero, 2, axis=1),
                        np.tile(GRAVITY, (2, 1)), dt, tuning, acceleration)
        for i, axis in enumerate((0, 2)):
            transfer = s / (tau[i]*s*s + (1+ka[i]*tau[i])*s + kg[i])
            expected = (transfer*np.exp(s*t)).imag
            observed = y[:, i, axis]
            tf_errors.append(np.max(np.abs((observed - expected)[t >= 60])))
            expected_a = (tau[i]*s*transfer*np.exp(s*t)).imag
            acceleration_errors.append(np.max(np.abs(
                (acceleration[:, i, axis] - expected_a)[t >= 60])))
    assert max(tf_errors) < 2e-5 and max(acceleration_errors) < 5e-5, (
        tf_errors, acceleration_errors)

    # Turn about the physical Y axis (paper Z). Test direction and the
    # closed-loop velocity-storage step response from Figure 1.
    rotation = Rotation.from_rotvec(np.column_stack(
        [0*jittered, .4*jittered, 0*jittered]))
    force, spin, initial, step, _ = pose_inputs(jittered, constant_v*0,
                                                rotation.as_quat(), 6, 6)
    omega_error = np.max(np.abs(spin - [0, 0, .4]))
    assert omega_error < 1e-10 and np.max(np.abs(force - GRAVITY)) < 1e-10
    c, estimated = simulate(force[:, None], spin[:, None], initial[None], step, "sickness")
    expected = .4*K_OMEGA/(1+K_OMEGA) * np.exp(
        -np.arange(len(force))*step/(TAU_CANAL*(1+K_OMEGA)))
    canal_error = np.max(np.abs(estimated[:, 0, 2] - expected))
    assert canal_error < 1e-9 and np.max(np.abs(c)) < 1e-9

    # Pitch changes the apparent gravity direction. Simultaneously
    # drive world-X translation and check reconstruction in the interior.
    pitch = Rotation.from_rotvec(np.column_stack([.7*jittered, 0*jittered, 0*jittered]))
    pos = np.column_stack([.5*jittered**2, 0*jittered, 0*jittered])
    force, spin, initial, step, _ = pose_inputs(jittered, pos, pitch.as_quat(), 6, 6)
    fine_t = np.linspace(jittered[0], jittered[-1], len(force))
    expected = Rotation.from_rotvec(np.column_stack(
        [.7*fine_t, 0*fine_t, 0*fine_t])).inv().apply(GRAVITY - [1, 0, 0])
    gif_error = np.max(np.abs((force - expected)[100:-100]))
    assert gif_error < 1e-8 and np.max(np.abs(spin - [.7, 0, 0])) < 1e-10
    scores = []
    for spacing in (.02, .01, .005):
        grid = np.arange(0, 15 + spacing/2, spacing)
        r = Rotation.from_rotvec(np.column_stack([.7*grid, 0*grid, 0*grid]))
        f = r.inv().apply(GRAVITY - np.column_stack(
            [np.sin(grid), 0*grid, 0*grid]))
        w = np.broadcast_to([.7, 0, 0], f.shape)
        c, _ = simulate(f[:, None], w[:, None], GRAVITY[None], spacing, "sickness")
        scores.append(float(np.trapezoid(np.linalg.norm(c[:, 0], axis=1), dx=spacing)))
    assert abs(scores[1]-scores[2]) < abs(scores[0]-scores[1]) < .001
    return (
        "# Synthetic validation\n\n"
        f"- Upright and tilted stationary equilibrium max error {equilibrium_error:.3g}\n"
        f"- Constant velocity interior GIF error {velocity_error:.3g} m/s²\n"
        f"- Eq. (2) sinusoidal gravity conflict max error {max(tf_errors):.3g} m/s²\n"
        f"- Eq. (3) sinusoidal acceleration conflict max error {max(acceleration_errors):.3g} m/s²\n"
        f"- Known-axis angular velocity max error {omega_error:.3g} rad/s\n"
        f"- Figure 1 velocity-storage step max error {canal_error:.3g} rad/s\n"
        f"- Combined motion interior GIF error {gif_error:.3g} m/s²\n"
        f"- Combined Eq. (12) scores at 20, 10 and 5 ms {scores}\n"
    )


def verify_calibration(archive):
    """Check the authors' labeled movement sequence in the official sample."""
    from zipfile import ZipFile

    with ZipFile(archive) as source:
        name, = [name for name in source.namelist()
                 if name.endswith("/sample_movement_data.csv")]
        with source.open(name) as handle:
            raw = pd.read_csv(handle)[POSE].to_numpy()
    t, p, q = raw[:, 0], raw[:, 1:4], raw[:, 4:]
    rotation = Rotation.from_quat(q)

    def median(values, start, finish):
        return np.median(values[(t >= start) & (t < finish)], axis=0)

    relative = (rotation[0].inv() * rotation).as_rotvec(degrees=True)
    checks = [
        ("back", median(p, 8, 12)[2] - median(p, 0, 5)[2], .2),
        ("forward", median(p, 8, 12)[2] - median(p, 14, 20)[2], .2),
        ("left step", median(p, 14, 20)[0] - median(p, 24, 29)[0], .2),
        ("right step", median(p, 34, 39)[0] - median(p, 24, 29)[0], .2),
        ("crouch", median(p, 42, 46)[1] - median(p, 49, 52)[1], .2),
        ("tiptoe", median(p, 54, 56)[1] - median(p, 49, 52)[1], .2),
        ("pitch down", -median(relative, 61, 66)[0], 30),
        ("pitch up", median(relative, 74, 79)[0], 30),
        ("yaw left", median(relative, 86, 91)[1], 30),
        ("yaw right", -median(relative, 96, 100)[1], 30),
        ("roll left", median(relative, 104, 109)[2], 30),
        ("roll right", -median(relative, 114, 120)[2], 30),
    ]
    if not all(value > minimum for _, value, minimum in checks):
        raise ValueError("Questset known-axis calibration did not pass")
    return "\n".join(f"- {name} {value:.3f} ({'m' if minimum < 1 else 'deg'})"
                     for name, value, minimum in checks)


def reconstruct_all(expanded):
    # Reuse the existing feature code without invoking its dataset writer.
    # Its saved 1-minute features were interpolated from up to five minutes
    # of input, so rebuild them on strictly pre-cutoff input for all horizons.
    sys.path.insert(0, str(ROOT))
    try:
        from src.features.build_second_generation_features import (
            extract_base_features, resample_movement,
        )
    finally:
        sys.path.pop(0)
    raw_root = ROOT / "data/raw/Questset"
    keys = ["participant_id", "game_speed", "window"]
    labels = expanded.set_index(keys, verify_integrity=True)
    eligibility = []
    by_window = {window: [] for window in WINDOWS}

    for cohort, folder in (("complete", "Complete data"), ("incomplete", "Incomplete data")):
        metadata = pd.read_csv(raw_root / folder / "dataset_info.csv")
        for _, row in metadata.iterrows():
            path = raw_root / folder / row["Movement filepath"]
            participant = path.parent.name
            speed = row["Game Speed"].lower()
            pose = pd.read_csv(path, usecols=POSE)[POSE]
            raw = pose.to_numpy()
            t, pos, q = raw[:, 0], raw[:, 1:4], raw[:, 4:]
            acceleration_features = None
            for window in WINDOWS:
                key = (participant, speed, f"{window//60}min")
                present = key in labels.index
                label = labels.loc[key] if present else {}
                values = dict(participant_id=participant, game_speed=speed, window_s=window,
                              cohort=cohort, game_name=row["Game Name"],
                              session_number=label.get("session_number", np.nan),
                              post_ssq_total=label.get("post_ssq_total", np.nan),
                              movement_file=path.name, in_expanded=present)
                mask = (t >= 0) & (t <= window)
                time, p, quaternion = t[mask], pos[mask], q[mask]
                gap = np.diff(np.r_[0, time, window]).max()
                occupied = np.unique(np.floor(time[time < window])).size / window
                valid = (np.isfinite(raw[mask]).all()
                         and (np.linalg.norm(quaternion, axis=1) > 0).all()
                         and (np.diff(time) > 0).all())
                jump = 0
                if valid and len(time) > 1:
                    orientation = Rotation.from_quat(quaternion)
                    angle = (orientation[:-1].inv() * orientation[1:]).magnitude()
                    jump = int(np.count_nonzero(
                        (np.linalg.norm(np.diff(p, axis=0), axis=1) > .10)
                        | (angle > np.deg2rad(30))))
                # Full-trace time supports eligibility only. Reconstruction
                # receives strictly the rows in [0, cutoff].
                raw_timing = (len(time) >= 3 and time[0] <= .5
                              and t[-1] >= window and occupied >= .95)
                reason = next((reason for fails, reason in (
                    (not present, "outside_expanded_window"),
                    (not raw_timing, "insufficient_raw_timing"),
                    (not valid, "invalid_pose_or_time"),
                    (gap > .1, "gap_over_100ms"),
                    (jump > 0, "suspected_tracking_jump"),
                ) if fails), "")
                values.update(first_time=t[0], last_recorded_time=t[-1],
                              last_used_time=time[-1] if len(time) else np.nan,
                              coverage=occupied, max_gap_s=gap, jump_count=jump,
                              raw_timing=raw_timing,
                              eligible_100ms=not reason, eligible_50ms=not reason and gap <= .05,
                              exclusion=reason)
                eligibility.append(values)
                if not reason:
                    if acceleration_features is None:
                        minute = pose[pose.time.between(0., 60.)]
                        legacy = extract_base_features(resample_movement(minute))
                        acceleration_features = {c: legacy[c.removeprefix("1min_")]
                                                 for c in ACCEL}
                    by_window[window].append((values | acceleration_features,
                                               time, p, quaternion))
    return pd.DataFrame(eligibility), by_window


def score_sessions(sessions, window, bandwidth, tunings):
    reconstructed = [pose_inputs(t, p, q, window, bandwidth)
                     for _, t, p, q in sessions]
    force, omega, gravity, step, acceleration = (
        np.stack(values, axis=1 if i in (0, 1, 4) else 0)
        for i, values in enumerate(zip(*reconstructed)))
    norm_acceleration = np.linalg.norm(acceleration, axis=2)
    output = {}
    for tuning in tunings:
        conflict, _ = simulate(force, omega, gravity, step, tuning)
        norm = np.linalg.norm(conflict, axis=2)
        integral = cumulative_trapezoid(norm, axis=0)[-1] * step
        rows = []
        for i, (metadata, *_pose) in enumerate(sessions):
            rows.append(metadata | {
                "accumulated": integral[i], "mean_conflict": norm[:, i].mean(),
                "max_conflict": norm[:, i].max(), "std_conflict": norm[:, i].std(),
                "p95_conflict": np.quantile(norm[:, i], .95),
                "p95_acceleration_m_s2": np.quantile(norm_acceleration[:, i], .95),
                "max_acceleration_m_s2": norm_acceleration[:, i].max(),
                "effective_duration_s": step[i] * (len(norm) - 1),
            })
        output[tuning] = pd.DataFrame(rows)
    return output


def predict(train, test, features):
    if not features:
        return np.full(len(test), train.target.mean())
    numeric = [feature for feature in features if feature != "game_name"]
    transforms = []
    if numeric:
        transforms.append(("numeric", make_pipeline(SimpleImputer(strategy="median"),
                           StandardScaler()), numeric))
    if "game_name" in features:
        transforms.append(("game", OneHotEncoder(handle_unknown="ignore"), ["game_name"]))
    assert train.target.nunique() == 2, "Training set contains one outcome class"
    pipeline = make_pipeline(
        ColumnTransformer(transforms),
        LogisticRegression(C=.1, class_weight="balanced", max_iter=5000, random_state=42))
    return pipeline.fit(train[features], train.target).predict_proba(test[features])[:, 1]


def thresholds(train, features):
    scores = np.empty(len(train))
    for fit, valid in GroupKFold(4).split(train, train.target, train.participant_id):
        scores[valid] = predict(train.iloc[fit], train.iloc[valid], features)
    positives = np.sort(scores[train.target.to_numpy() == 1])
    cutoff = positives[len(positives) - int(np.ceil(.90 * len(positives)))]
    return cutoff


def predictions(data, holdout_game=False):
    groups = data.participant_id
    if holdout_game:
        folds = []
        for game in sorted(data.game_name.unique()):
            test = data.game_name.eq(game)
            train = ~test & ~groups.isin(groups[test])
            candidate = data[train]
            if candidate.target.nunique() < 2 or candidate.participant_id.nunique() < 4:
                continue
            splits = GroupKFold(4).split(candidate, candidate.target, candidate.participant_id)
            if any(candidate.iloc[fit].target.nunique() < 2 for fit, _ in splits):
                continue
            folds.append((game, np.flatnonzero(train), np.flatnonzero(test)))
    else:
        folds = [(str(i), fit, test) for i, (fit, test) in enumerate(
            GroupKFold(5).split(data, data.target, groups), start=1)]
    unique = ["participant_id", "session_number", "game_name", "cohort",
              "post_ssq_total", "target", "window_s", "accumulated"]
    outputs = []
    for fold, fit, test in folds:
        train, valid = data.iloc[fit], data.iloc[test]
        assert not set(train.participant_id) & set(valid.participant_id)
        for name, features in MODELS.items():
            scores = predict(train, valid, features)
            cutoff = thresholds(train, features)
            # A constant prevalence score has one non-empty operating point.
            # Use its training-fold score as the threshold for 90% recall.
            target_cutoff = train.target.mean() if name == "B0" else cutoff
            outputs.append(valid[unique].assign(
                model=name, fold=fold, probability=scores,
                train_sessions=len(train), train_high_risk=int(train.target.sum()),
                threshold_90=target_cutoff, predicted=scores >= .5,
                predicted_90=scores >= target_cutoff,
                regime="held_out_game" if holdout_game else "grouped_cv"))
    return pd.concat(outputs, ignore_index=True) if outputs else pd.DataFrame()


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def discrimination(target, scores):
    two_classes = np.unique(target).size == 2
    return dict(roc_auc=roc_auc_score(target, scores) if two_classes else np.nan,
                average_precision=average_precision_score(target, scores)
                if two_classes else np.nan)


def operating(target, called):
    tp = int(np.sum(target & called))
    fp = int(np.sum(~target & called))
    fn = int(np.sum(target & ~called))
    tn = int(np.sum(~target & ~called))
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn), specificity=ratio(tn, tn+fp),
                false_positive_rate=ratio(fp, tn+fp), f1=ratio(2*tp, 2*tp+fp+fn))


def metrics(prediction):
    p = prediction.probability.to_numpy()
    target = prediction.target.to_numpy(dtype=bool)
    at_target = operating(target, prediction.predicted_90.to_numpy())
    return dict(**discrimination(target, p), brier=np.mean((p - target)**2),
                **operating(target, prediction.predicted.to_numpy()),
                **{k + "_90": v for k, v in at_target.items()})


def bootstrap(prediction, reference, iterations=500):
    """Participant-cluster intervals conditional on fixed OOF predictions."""
    rng = np.random.default_rng(42)
    clusters = list(prediction.groupby("participant_id").indices.values())
    keys = ("roc_auc", "average_precision", "precision_90", "recall_90",
            "delta_average_precision_vs_b2", "delta_precision_90_vs_b2")
    reference = reference.set_index(["participant_id", "session_number"])
    reference = reference.loc[pd.MultiIndex.from_frame(
        prediction[["participant_id", "session_number"]])]
    assert np.array_equal(reference.target, prediction.target)
    p_ref = reference.probability.to_numpy()
    called_ref = reference.predicted_90.to_numpy()
    draws = []
    for _ in range(iterations):
        selected = rng.integers(0, len(clusters), len(clusters))
        positions = np.concatenate([clusters[i] for i in selected])
        sample = prediction.iloc[positions]
        p = sample.probability.to_numpy()
        target = sample.target.to_numpy(dtype=bool)
        calls = operating(target, sample.predicted_90.to_numpy())
        ranked = discrimination(target, p)
        ref_ranked = discrimination(target, p_ref[positions])
        ref_calls = operating(target, called_ref[positions])
        draws.append(ranked | {
            "precision_90": calls["precision"], "recall_90": calls["recall"],
            "delta_average_precision_vs_b2": (
                ranked["average_precision"] - ref_ranked["average_precision"]),
            "delta_precision_90_vs_b2": calls["precision"] - ref_calls["precision"],
        })
    frame = pd.DataFrame(draws)
    return {f"{key}_ci_{name}": frame[key].quantile(q)
            for key in keys for name, q in (("low", .025), ("high", .975))}


def association(data):
    score = data.accumulated
    ssq = data.post_ssq_total
    rho = spearmanr(score, ssq).statistic if score.nunique() > 1 and ssq.nunique() > 1 else np.nan
    return dict(spearman_rho=rho, **discrimination(data.target, score))


def game_analysis(data, oof):
    rows = []
    for game, sample in data.groupby("game_name"):
        common = dict(game_name=game, sessions=len(sample), high_risk=int(sample.target.sum()),
                      participants=sample.participant_id.nunique())
        for name, values in (("conflict", sample.accumulated), ("ssq", sample.post_ssq_total)):
            for q in (.25, .5, .75):
                common[f"{name}_p{int(q*100)}"] = values.quantile(q)
        rows.append(common | association(sample) | {"model": "raw_conflict"})
        for model, preds in oof[oof.game_name.eq(game)].groupby("model"):
            rows.append(common | metrics(preds) | {"model": model})
    return pd.DataFrame(rows)


def save_plot(filename, title, xlabel, ylabel, series, xlim, ylim, labels=()):
    """Write a small dependency-free SVG figure with numeric axes."""
    width, height = 860, 470
    left, right, top, bottom = 82, 675, 57, 385
    colors = ["#235789", "#ae3b47", "#228270", "#7956a8",
              "#935816", "#35534b", "#586779"]

    def xp(x):
        return left + (right-left)*(x-xlim[0])/(xlim[1]-xlim[0])

    def yp(y):
        return bottom - (bottom-top)*(y-ylim[0])/(ylim[1]-ylim[0])

    def label(x, y, value, anchor="middle", extra=""):
        return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" {extra}>'
                f'{escape(str(value))}</text>')

    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">',
             f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="13" fill="#172334">',
             label(left, 29, title, "start", 'font-size="21" font-weight="bold"')]
    for value in np.linspace(*ylim, 6):
        y = yp(value)
        lines.extend([f'<path d="M{left} {y}H{right}" stroke="#dce3e8"/>',
                      label(left-9, y+4, f"{value:.2g}", "end")])
    ticks = enumerate(labels) if labels else ((v, f"{v:.2g}") for v in np.linspace(*xlim, 6))
    for value, caption in ticks:
        lines.append(label(xp(value), bottom+20, caption))
    lines.extend([label((left+right)/2, bottom+54, xlabel),
                  label(22, (top+bottom)/2, ylabel,
                        extra=f'transform="rotate(-90 22 {(top+bottom)/2})"')])
    for i, (name, x, y, connected) in enumerate(series):
        color = colors[i % len(colors)]
        lines.append(label(right+14, top+17*i, name, "start", f'fill="{color}"'))
        coords = [(xp(a), yp(b)) for a, b in zip(x, y) if np.isfinite(a+b)]
        if connected:
            points = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
            lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
        else:
            lines.extend(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="3" fill="{color}" opacity=".65"/>'
                         for a, b in coords)
    lines.append("</g></svg>")
    (OUTPUT / filename).write_text("\n".join(lines), encoding="utf-8")


def plots(data, oof, comparison):
    rng = np.random.default_rng(42)
    games = list(data.groupby("game_name"))
    upper = float(data.accumulated.max()) * 1.08
    save_plot("conflict_by_game.svg", "Three-minute accumulated conflict by game", "Game",
              "Accumulated conflict (m/s)", [
                  (game, i + rng.uniform(-.16, .16, len(group)), group.accumulated, False)
                  for i, (game, group) in enumerate(games)],
              (-.45, len(games)-.55), (0, upper),
              labels=tuple(game for game, _ in games))
    save_plot("conflict_vs_ssq.svg", "Three-minute conflict and post-session SSQ",
              "Accumulated conflict (m/s)", "Post-session SSQ", [
                  (game, group.accumulated, group.post_ssq_total, False)
                  for game, group in games],
              (0, upper), (0, data.post_ssq_total.max()*1.08))
    curves = []
    for model, group in oof.groupby("model"):
        precision, recall, _ = precision_recall_curve(group.target, group.probability)
        curves.append((model, recall, precision, True))
    save_plot("precision_recall.svg", "Three-minute participant-grouped precision–recall",
              "Recall", "Precision", curves, (0, 1), (0, 1))
    ranked = comparison.set_index("model").loc[list(MODELS)]
    x = np.arange(len(ranked))
    save_plot("model_performance.svg", "Three-minute participant-grouped model comparison",
              "Model", "Metric", [(name, x + offset, ranked[column], False)
              for offset, (name, column) in zip(np.linspace(-.18, .18, 4), (
                  ("ROC-AUC", "roc_auc"), ("Average precision", "average_precision"),
                  ("Target precision", "precision_90"), ("Achieved recall", "recall_90")))],
              (-.35, len(ranked)-.65), (0, 1), labels=tuple(ranked.index))


def add_targets(frame):
    return frame.assign(target=frame.post_ssq_total.gt(30))


def run(archive, synthetic_only):
    if not __debug__:
        raise RuntimeError("Run without -O so validation checks are active")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = validate()
    (OUTPUT / "synthetic_validation_report.md").write_text(report, encoding="utf-8")
    if synthetic_only:
        print(report, flush=True)
        return
    calibration = verify_calibration(archive)
    (OUTPUT / "coordinate_validation.md").write_text(
        "# Questset known-axis calibration\n\n" + calibration + "\n", encoding="utf-8")
    print("Synthetic validation and official known-axis calibration passed.", flush=True)
    expanded = pd.read_csv(ROOT / "data/processed/questset_expanded_features.csv")
    eligibility, windows = reconstruct_all(expanded)
    eligibility.to_csv(OUTPUT / "session_eligibility.csv", index=False)
    score_tables, comparisons, game_tables, prediction_tables, sensitivity = [], [], [], [], []
    for window, sessions in windows.items():
        print(f"Scoring {len(sessions)} windows of {window} s.", flush=True)
        tunings = tuple(PARAMETERS) if window == 180 else ("sickness",)
        scores = score_sessions(sessions, window, 6, tunings)
        data = add_targets(scores["sickness"])
        oof = predictions(data)
        comparison = pd.DataFrame([
            dict(window_s=window, model=name, sessions=len(group),
                 high_risk=int(group.target.sum()), **metrics(group),
                 **(bootstrap(group, oof[oof.model.eq("B2")]) if window == 180 else {}))
            for name, group in oof.groupby("model")
        ])
        score_tables.append(data)
        comparisons.append(comparison)
        game_tables.append(game_analysis(data, oof).assign(window_s=window, regime="grouped_cv"))
        prediction_tables.append(oof)
        if window == 180:
            held_out = predictions(data, holdout_game=True)
            if not held_out.empty:
                prediction_tables.append(held_out)
                game_tables.append(game_analysis(
                    data[data.game_name.isin(held_out.game_name.unique())], held_out
                ).assign(window_s=window, regime="held_out_game"))
            plots(data, oof, comparison)
        variants = [(100, 6, name, table) for name, table in scores.items()]
        variants.append((50, 6, "sickness", data[data.eligible_50ms]))
        if window == 180:
            for bandwidth in (3, 9):
                alternate = score_sessions(sessions, window, bandwidth, ("sickness",))
                variants.append((100, bandwidth, "sickness", alternate["sickness"]))
                table = alternate["sickness"]
                variants.append((50, bandwidth, "sickness", table[table.eligible_50ms]))
        for gap, bandwidth, tuning, table in variants:
            table = add_targets(table)
            p = oof if gap == 100 and bandwidth == 6 and tuning == "sickness" else predictions(table)
            reference = data.set_index(["participant_id", "session_number"]).accumulated
            paired = table.set_index(["participant_id", "session_number"]).accumulated
            agreement = spearmanr(paired, reference.reindex(paired.index)).statistic
            sensitivity.extend(dict(
                window_s=window, max_gap_ms=gap, bandwidth_hz=bandwidth, tuning=tuning,
                model=name, n=len(table), high_risk=int(table.target.sum()),
                score_rank_agreement=agreement,
                median_session_p95_acceleration_m_s2=table.p95_acceleration_m_s2.median(),
                **{"raw_" + k: v for k, v in association(table).items()}, **metrics(group),
            ) for name, group in p.groupby("model"))
    for filename, tables in {
        "session_conflict_scores.csv": score_tables, "model_comparison.csv": comparisons,
        "per_game_analysis.csv": game_tables, "out_of_fold_predictions.csv": prediction_tables,
        "sensitivity_analysis.csv": [pd.DataFrame(sensitivity)],
    }.items():
        pd.concat(tables, ignore_index=True).to_csv(OUTPUT / filename, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-archive", type=Path,
                        default=Path.home() / "Downloads/questset-main.zip",
                        help="Official Questset repository archive with its labeled pose sample")
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    run(args.calibration_archive, args.synthetic_only)
