"""Jin et al. (2018) head-movement baseline, adapted to Questset.

Paper: W. Jin, J. Fan, D. Gromala, P. Pasquier, "Automatic Prediction of
Cybersickness for Virtual Reality Games", IEEE GEM 2018, pp. 382-389.

What is kept from the paper
    * HMD position + rotation downsampled to 2 Hz.
    * 14 head-movement channels per time step:
        linear speed (3)          = first difference of position
        acceleration (3)          = first difference of speed
        quaternion 1st diff (4)
        quaternion 2nd diff (4)
    * 30-s windows (60 frames at 2 Hz) with a 10-frame step; each window
      inherits its session's label (their augmentation).
    * Six statistics per channel (mean, SD, skewness, kurtosis, max, min)
      -> 84 features per window (their "Set 2" without visual/individual parts).
    * RBF-kernel SVR with grid search over C and gamma.

What is adapted (state this in the report)
    * Visual features dropped: Questset has no screen recordings.
    * Label = Questset post-game SSQ total (paper used a 0-10 rating that
      correlated r = 0.838 with SSQ).
    * Evaluation uses the project's participant-grouped cv_fold, not the
      paper's random window split (which leaks windows between train/test).
    * Session prediction = mean of its window predictions.
    * Only the first --horizon seconds are used, matching the early-prediction task.
    * Classification variant: RBF SVC on the same features for high_risk_true
      (post SSQ > 30), so it is comparable with the proposed risk model.

Run from the repo root:
    python src/models/evaluate_jin_baseline.py --archive /path/to/Questset.zip --horizon 60
"""

import argparse
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from evaluate_lin_baselines import load_sessions, report_metrics

POSITION = [f"HeadPos{axis}" for axis in "XYZ"]
QUATERNION = [f"HeadOrientation{axis}" for axis in "WXYZ"]

JIN_HZ = 2.0          # paper downsamples to 2 Hz
WINDOW_FRAMES = 60    # 30 s at 2 Hz
STEP_FRAMES = 10      # 5 s step
PARAM_GRID = {"model__C": [0.1, 1, 10, 100], "model__gamma": ["scale", 0.001, 0.01, 0.1]}


# ============================================================
# 1. Raw movement -> 2 Hz grid -> 14 channels
# ============================================================

def resample_2hz(raw: pd.DataFrame, horizon: float) -> pd.DataFrame:
    """Sort, de-duplicate, fix quaternion sign flips, interpolate to 2 Hz."""
    raw = raw.sort_values("time").drop_duplicates("time")
    raw = raw.loc[raw["time"].between(0, horizon)]
    if len(raw) < 2:
        raise ValueError("fewer than two samples inside the horizon")

    q = raw[QUATERNION].to_numpy(dtype=float)
    # q and -q are the same rotation; make consecutive quaternions agree in sign
    # so differences and interpolation do not jump.
    signs = np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1.0, 1.0)
    q = q * np.r_[1.0, np.cumprod(signs)][:, None]

    t = raw["time"].to_numpy(dtype=float)
    grid = np.arange(t[0], t[-1] + 1e-9, 1.0 / JIN_HZ)
    out = {"time": grid}
    for j, col in enumerate(QUATERNION):
        out[col] = np.interp(grid, t, q[:, j])
    for col in POSITION:
        out[col] = np.interp(grid, t, raw[col].to_numpy(dtype=float))
    out = pd.DataFrame(out)
    qn = out[QUATERNION].to_numpy()
    out[QUATERNION] = qn / np.linalg.norm(qn, axis=1, keepdims=True)
    return out


def jin_channels(grid: pd.DataFrame) -> np.ndarray:
    """14 per-frame channels from the paper (frames x 14)."""
    pos = grid[POSITION].to_numpy()
    q = grid[QUATERNION].to_numpy()
    speed = np.diff(pos, axis=0)          # (n-1, 3)
    accel = np.diff(speed, axis=0)        # (n-2, 3)
    dq1 = np.diff(q, axis=0)              # (n-1, 4)
    dq2 = np.diff(dq1, axis=0)            # (n-2, 4)
    n = len(accel)                        # align all channels to the shortest
    return np.hstack([speed[-n:], accel, dq1[-n:], dq2])


# ============================================================
# 2. Windows -> 84 statistics
# ============================================================

def window_features(channels: np.ndarray) -> np.ndarray:
    """Slide 60-frame windows (10-frame step); 6 stats x 14 channels each.

    If the horizon is shorter than 30 s (fewer frames than a window), the whole
    trace is used as a single window.
    """
    n = len(channels)
    if n < 4:
        raise ValueError("too few frames for statistics")
    starts = range(0, n - WINDOW_FRAMES + 1, STEP_FRAMES) if n >= WINDOW_FRAMES else [0]
    rows = []
    for s in starts:
        w = channels[s:s + WINDOW_FRAMES]
        stats = [w.mean(0), w.std(0), skew(w, axis=0), kurtosis(w, axis=0), w.max(0), w.min(0)]
        rows.append(np.nan_to_num(np.concatenate(stats)))  # constant channel -> 0 skew/kurt
    return np.vstack(rows)


def collect_windows(sessions: pd.DataFrame, archive_path: Path, horizon: float):
    """Window feature matrix + the session index each window belongs to."""
    X, owner = [], []
    with ZipFile(archive_path) as archive:
        members = defaultdict(list)
        for name in archive.namelist():
            path = PurePosixPath(name)
            if "Complete data" in path.parts and path.name.endswith("_movement.csv"):
                members[path.name].append(name)
        for index, row in sessions.iterrows():
            filename = PurePosixPath(row["movement_filepath"]).name
            try:
                if len(members[filename]) != 1:
                    raise ValueError(f"expected one archive member, found {len(members[filename])}")
                with archive.open(members[filename][0]) as handle:
                    raw = pd.read_csv(handle, usecols=["time", *POSITION, *QUATERNION])
                feats = window_features(jin_channels(resample_2hz(raw, horizon)))
            except (ValueError, pd.errors.ParserError) as error:
                print(f"Excluded {row['participant_id']} session {row['session_number']}: {error}")
                continue
            X.append(feats)
            owner.extend([index] * len(feats))
    return np.vstack(X), np.asarray(owner)


# ============================================================
# 3. Cross-validated evaluation on the project's folds
# ============================================================

def fit_predict(estimator, X_win, y_win, groups_win, X_test_win, scoring):
    """Inner participant-grouped grid search, then predict test windows."""
    pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    inner = GroupKFold(n_splits=3)
    search = GridSearchCV(pipe, PARAM_GRID, cv=inner, scoring=scoring, n_jobs=-1)
    search.fit(X_win, y_win, groups=groups_win)
    return search, search.best_estimator_


def evaluate(sessions: pd.DataFrame, X: np.ndarray, owner: np.ndarray) -> None:
    kept = sessions.loc[np.unique(owner)]
    folds = kept["cv_fold"].to_numpy()
    y_reg = kept["post_ssq_total"].to_numpy(dtype=float)
    y_cls = kept["high_risk_true"].to_numpy(dtype=int)
    pid = kept["participant_id"].to_numpy()
    index = kept.index.to_numpy()

    reg_pred = np.empty(len(kept))
    cls_prob = np.empty(len(kept))
    mean_pred = np.empty(len(kept))
    constant_prob = np.empty(len(kept))

    for fold in sorted(set(folds)):
        tr, te = folds != fold, folds == fold
        tr_idx, te_idx = index[tr], index[te]
        win_tr = np.isin(owner, tr_idx)
        win_te = np.isin(owner, te_idx)
        owner_te = owner[win_te]

        # each training window inherits its session's label / participant
        lookup = kept.loc[owner[win_tr]]
        groups = lookup["participant_id"].to_numpy()

        mean_pred[te] = y_reg[tr].mean()
        constant_prob[te] = y_cls[tr].mean()

        # Regression: SVR on post-game SSQ
        _, svr = fit_predict(SVR(kernel="rbf"), X[win_tr],
                             lookup["post_ssq_total"].to_numpy(dtype=float),
                             groups, X[win_te], "neg_mean_absolute_error")
        window_pred = svr.predict(X[win_te])
        reg_pred[te] = [np.clip(window_pred[owner_te == i].mean(), 0, 235.62) for i in te_idx]

        # Classification: SVC on high_risk_true (post SSQ > 30)
        search, svc = fit_predict(
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42),
            X[win_tr], lookup["high_risk_true"].to_numpy(dtype=int),
            groups, X[win_te], "average_precision")
        window_prob = svc.predict_proba(X[win_te])[:, 1]
        cls_prob[te] = [window_prob[owner_te == i].mean() for i in te_idx]
        print(f"Fold {fold}: test sessions={te.sum()}, positives={y_cls[te].sum()}, "
              f"SVC best={search.best_params_}")

    print(f"\nSessions={len(kept)}, participants={len(set(pid))}, "
          f"windows={len(X)}, features per window={X.shape[1]}")

    print("\nRegression: post-game SSQ")
    print(f"{'Model':<28} {'MAE':>8} {'RMSE':>8} {'R2':>8}")
    for name, pred in (("Mean baseline", mean_pred), ("Jin et al. SVR (head only)", reg_pred)):
        print(f"{name:<28} {mean_absolute_error(y_reg, pred):8.3f} "
              f"{np.sqrt(mean_squared_error(y_reg, pred)):8.3f} {r2_score(y_reg, pred):8.3f}")

    print("\nClassification: high risk (post SSQ > 30)")
    scores = {"Constant risk": constant_prob,
              "Jin et al. SVC (head only)": cls_prob,
              "Proposed acceleration": kept["risk_probability"].to_numpy()}
    report_metrics(y_cls, scores)

    out = kept[["participant_id", "session_number", "cv_fold", "post_ssq_total", "high_risk_true"]].copy()
    out["jin_svr_ssq_pred"] = reg_pred
    out["jin_svc_risk_prob"] = cls_prob
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", type=Path, default=Path.home() / "Downloads/Questset.zip")
    parser.add_argument("--horizon", type=float, default=60.0,
                        help="seconds of movement to use (60, 180, 300)")
    parser.add_argument("--out", type=Path, default=None,
                        help="optional CSV for per-session predictions")
    args = parser.parse_args()

    sessions = load_sessions()
    X, owner = collect_windows(sessions, args.archive, args.horizon)
    predictions = evaluate(sessions, X, owner)
    if args.out:
        predictions.to_csv(args.out, index=False)
        print(f"\nSaved per-session predictions to {args.out}")


if __name__ == "__main__":
    main()
