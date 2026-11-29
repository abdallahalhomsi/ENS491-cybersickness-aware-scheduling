
import numpy as np


FEATURE_NAMES = [
    "acceleration_3d_mean",
    "acceleration_3d_std",
    "acceleration_3d_p95",
    "jerk_3d_mean",
    "jerk_3d_std",
    "jerk_3d_p95",
    "direction_change_mean",
    "direction_change_p95",
    "angular_speed_change_mean",
    "angular_speed_change_std",
    "angular_speed_change_p95",
    "valid_velocity_fraction",
    "valid_acceleration_3d_fraction",
]


def summarize(values, name):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            f"{name}_mean": np.nan,
            f"{name}_std": np.nan,
            f"{name}_p95": np.nan,
        }

    return {
        f"{name}_mean": float(np.mean(values)),
        f"{name}_std": float(np.std(values)),
        f"{name}_p95": float(np.percentile(values, 95)),
    }


def compute_advanced_motion_features(
    df,
    tracking_jump_threshold=0.10,
):
    """
    Extract movement features from one observation window.

    Position units are assumed to be meters.
    Time units are assumed to be seconds.

    Original scalar-speed acceleration is not changed.
    """

    result = {name: np.nan for name in FEATURE_NAMES}

    if len(df) < 4:
        return result

    time = df["time"].to_numpy(dtype=float)

    pos = df[
        ["HeadPosX", "HeadPosY", "HeadPosZ"]
    ].to_numpy(dtype=float)

    quat = df[
        [
            "HeadOrientationW",
            "HeadOrientationX",
            "HeadOrientationY",
            "HeadOrientationZ",
        ]
    ].to_numpy(dtype=float)

    # -----------------------------------------
    # 1. Three-dimensional velocity
    # -----------------------------------------

    dt = np.diff(time)
    displacement = np.diff(pos, axis=0)
    distance = np.linalg.norm(displacement, axis=1)

    valid_step = (
        np.isfinite(dt)
        & (dt > 0)
        & np.isfinite(distance)
        & (distance <= tracking_jump_threshold)
        & np.all(np.isfinite(displacement), axis=1)
    )

    velocity_3d = np.full(
        (len(dt), 3), np.nan, dtype=float
    )

    velocity_3d[valid_step] = (
        displacement[valid_step]
        / dt[valid_step, None]
    )

    velocity_time = (time[:-1] + time[1:]) / 2.0

    result["valid_velocity_fraction"] = float(
        np.mean(valid_step)
    )

    # -----------------------------------------
    # 2. True 3D acceleration magnitude
    # -----------------------------------------

    dt_acc = np.diff(velocity_time)

    acceleration_3d = np.full(
        (len(dt_acc), 3), np.nan, dtype=float
    )

    valid_acc = (
        (dt_acc > 0)
        & np.isfinite(dt_acc)
        & np.all(np.isfinite(velocity_3d[:-1]), axis=1)
        & np.all(np.isfinite(velocity_3d[1:]), axis=1)
    )

    acceleration_3d[valid_acc] = (
        velocity_3d[1:][valid_acc]
        - velocity_3d[:-1][valid_acc]
    ) / dt_acc[valid_acc, None]

    acceleration_magnitude = np.linalg.norm(
        acceleration_3d, axis=1
    )

    result.update(
        summarize(acceleration_magnitude, "acceleration_3d")
    )

    result["valid_acceleration_3d_fraction"] = float(
        np.mean(valid_acc)
    ) if len(valid_acc) else np.nan

    # -----------------------------------------
    # 3. True 3D jerk magnitude
    # -----------------------------------------

    acceleration_time = (
        velocity_time[:-1] + velocity_time[1:]
    ) / 2.0

    dt_jerk = np.diff(acceleration_time)

    jerk_3d = np.full(
        (len(dt_jerk), 3), np.nan, dtype=float
    )

    valid_jerk = (
        (dt_jerk > 0)
        & np.isfinite(dt_jerk)
        & np.all(np.isfinite(acceleration_3d[:-1]), axis=1)
        & np.all(np.isfinite(acceleration_3d[1:]), axis=1)
    )

    jerk_3d[valid_jerk] = (
        acceleration_3d[1:][valid_jerk]
        - acceleration_3d[:-1][valid_jerk]
    ) / dt_jerk[valid_jerk, None]

    jerk_magnitude = np.linalg.norm(jerk_3d, axis=1)

    result.update(
        summarize(jerk_magnitude, "jerk_3d")
    )

    # -----------------------------------------
    # 4. Movement direction changes
    # -----------------------------------------

    v1 = velocity_3d[:-1]
    v2 = velocity_3d[1:]

    norm1 = np.linalg.norm(v1, axis=1)
    norm2 = np.linalg.norm(v2, axis=1)

    valid_direction = (
        np.all(np.isfinite(v1), axis=1)
        & np.all(np.isfinite(v2), axis=1)
        & (norm1 > 1e-6)
        & (norm2 > 1e-6)
    )

    direction_angles = np.full(
        len(v1), np.nan, dtype=float
    )

    if np.any(valid_direction):
        cosine = np.sum(
            v1[valid_direction] * v2[valid_direction],
            axis=1
        ) / (
            norm1[valid_direction]
            * norm2[valid_direction]
        )

        direction_angles[valid_direction] = (
            np.degrees(
                np.arccos(np.clip(cosine, -1.0, 1.0))
            )
        )

    direction_stats = summarize(
        direction_angles, "direction_change"
    )

    result["direction_change_mean"] = (
        direction_stats["direction_change_mean"]
    )
    result["direction_change_p95"] = (
        direction_stats["direction_change_p95"]
    )

    # -----------------------------------------
    # 5. Angular speed change
    # -----------------------------------------

    qnorm = np.linalg.norm(quat, axis=1)
    valid_q = (
        np.all(np.isfinite(quat), axis=1)
        & np.isfinite(qnorm)
        & (qnorm > 0)
    )

    normalized_q = np.full_like(quat, np.nan)
    normalized_q[valid_q] = (
        quat[valid_q] / qnorm[valid_q, None]
    )

    valid_rotation = (
        valid_q[:-1]
        & valid_q[1:]
        & (dt > 0)
    )

    angular_speed = np.full(
        len(dt), np.nan, dtype=float
    )

    if np.any(valid_rotation):
        dots = np.abs(np.sum(
            normalized_q[:-1][valid_rotation]
            * normalized_q[1:][valid_rotation],
            axis=1,
        ))

        angles = 2.0 * np.arccos(
            np.clip(dots, 0.0, 1.0)
        )

        angular_speed[valid_rotation] = (
            angles / dt[valid_rotation]
        )

    dt_ang = np.diff(velocity_time)

    valid_ang_acc = (
        (dt_ang > 0)
        & np.isfinite(angular_speed[:-1])
        & np.isfinite(angular_speed[1:])
    )

    angular_speed_change = np.full(
        len(dt_ang), np.nan, dtype=float
    )

    angular_speed_change[valid_ang_acc] = (
        np.abs(np.diff(angular_speed)[valid_ang_acc])
        / dt_ang[valid_ang_acc]
    )

    result.update(
        summarize(
            angular_speed_change,
            "angular_speed_change"
        )
    )

    return result
