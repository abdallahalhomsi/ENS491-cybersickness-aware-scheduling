"""Simulator Sickness Questionnaire scoring (Kennedy et al., 1993) and session labels.

Kennedy, Lane, Berbaum & Lilienthal (1993), Int. J. Aviation Psychology 3(3):203-220.
Each of the 16 symptoms is rated 0-3. Raw cluster sums use the standard item
mapping, in which several items belong to two clusters:

    N = N_raw * 9.54     O = O_raw * 7.58     D = D_raw * 13.92
    Total = (N_raw + O_raw + D_raw) * 3.74

The project's earlier pipeline used Total = sum(16 items) * 3.74, kept here as
`ssq_scores_legacy` for the appendix comparison only.

Run as a script to write data/processed/questset_sessions_with_ssq_kennedy.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/Questset"
OUTPUT = ROOT / "data/processed/questset_sessions_with_ssq_kennedy.csv"
COHORTS = (("complete", "Complete data"), ("incomplete", "Incomplete data"))

SYMPTOMS = [
    "General discomfort", "Fatigue", "Headache", "Eyestrain", "Difficulty focusing",
    "Increased salivation", "Nausea", "Difficulty concentrating", "Fullness of the head",
    "Blurred vision", "Dizziness (eyes closed)", "Dizziness (eyes open)", "Vertigo",
    "Stomach awareness", "Burping", "Sweating",
]
NAUSEA_ITEMS = ["General discomfort", "Increased salivation", "Sweating", "Nausea",
                "Difficulty concentrating", "Stomach awareness", "Burping"]
OCULOMOTOR_ITEMS = ["General discomfort", "Fatigue", "Headache", "Eyestrain",
                    "Difficulty focusing", "Difficulty concentrating", "Blurred vision"]
DISORIENTATION_ITEMS = ["Difficulty focusing", "Nausea", "Fullness of the head",
                        "Blurred vision", "Dizziness (eyes closed)", "Dizziness (eyes open)",
                        "Vertigo"]
SEVERITY = {"None": 0, "Slight": 1, "Moderate": 2, "Severe": 3}
HIGH_RISK_THRESHOLD = 30.0


def ssq_ratings(frame):
    """Map verbal ratings to 0-3. A literal 'None' (or NaN, which is how pandas
    reads 'None' unless keep_default_na=False) means no symptom."""
    ratings = {}
    for item in SYMPTOMS:
        column = frame[item]
        text = column.where(column.notna(), "None").astype(str).str.strip()
        mapped = text.map(SEVERITY)
        if mapped.isna().any():
            bad = sorted(set(text[mapped.isna()]))
            raise ValueError(f"Unknown SSQ rating(s) in {item!r}: {bad}")
        ratings[item] = mapped.astype(int)
    return pd.DataFrame(ratings, index=frame.index)


def kennedy_ssq_scores(frame):
    """Return Kennedy (1993) raw cluster sums, weighted subscales and total."""
    r = ssq_ratings(frame)
    n_raw = r[NAUSEA_ITEMS].sum(axis=1)
    o_raw = r[OCULOMOTOR_ITEMS].sum(axis=1)
    d_raw = r[DISORIENTATION_ITEMS].sum(axis=1)
    return pd.DataFrame({
        "nausea_raw": n_raw, "oculomotor_raw": o_raw, "disorientation_raw": d_raw,
        "ssq_nausea": n_raw * 9.54, "ssq_oculomotor": o_raw * 7.58,
        "ssq_disorientation": d_raw * 13.92,
        "ssq_total": (n_raw + o_raw + d_raw) * 3.74,
    }, index=frame.index)


def ssq_scores_legacy(frame):
    """Earlier project scoring: total = sum of all 16 ratings * 3.74 (not Kennedy)."""
    return pd.DataFrame({"ssq_total_legacy": ssq_ratings(frame).sum(axis=1) * 3.74},
                        index=frame.index)


def session_manifest():
    """One row per recorded session with order-derived session number."""
    rows = []
    for cohort, folder in COHORTS:
        info = pd.read_csv(RAW / folder / "dataset_info.csv")
        for _, r in info.iterrows():
            speed = r["Game Speed"].lower()
            movement = Path(r["Movement filepath"])
            rows.append(dict(
                participant_id=movement.parent.name, cohort=cohort,
                # Order 1 = slow game first; order 2 = fast game first.
                session_number=1 if (speed == "slow") == (r["Order"] == 1) else 2,
                game_name=r["Game Name"], game_speed=speed, group=int(r["Group"]),
                order=int(r["Order"]), movement_file=movement.name,
                movement_filepath=str(movement), traffic_filepath=r["Traffic filepath"]))
    manifest = pd.DataFrame(rows)
    if manifest.duplicated(["participant_id", "session_number"]).any():
        raise ValueError("Duplicate participant/session keys")
    return manifest


def build_sessions_with_kennedy():
    """Attach Kennedy and legacy pre/post scores to every session (Q2s-1 / Q2s)."""
    questionnaires = []
    for cohort, folder in COHORTS:
        ssq = pd.read_csv(RAW / folder / "SSQ.csv", keep_default_na=False)
        scored = pd.concat([ssq[["ID", "Questionnaire number"]], kennedy_ssq_scores(ssq),
                            ssq_scores_legacy(ssq)], axis=1)
        questionnaires.append(scored)
    q = pd.concat(questionnaires, ignore_index=True)
    if q.duplicated(["ID", "Questionnaire number"]).any():
        raise ValueError("Duplicate questionnaire records")
    q = q.set_index(["ID", "Questionnaire number"])
    sessions = session_manifest()
    columns = ["ssq_nausea", "ssq_oculomotor", "ssq_disorientation", "ssq_total",
               "ssq_total_legacy"]
    for when, offset in (("pre", 1), ("post", 0)):
        keys = list(zip(sessions.participant_id, sessions.session_number * 2 - offset))
        values = q.reindex(keys)[columns].reset_index(drop=True)
        for c in columns:
            name = c.replace("ssq_", f"{when}_ssq_")
            sessions[name] = values[c].to_numpy()
    # The previous session's post-SSQ (Q2) exists only for second sessions.
    previous = q.reindex(list(zip(sessions.participant_id, np.full(len(sessions), 2))))
    sessions["previous_post_ssq_total"] = np.where(
        sessions.session_number.eq(2), previous.ssq_total.to_numpy(), np.nan)
    if sessions[["pre_ssq_total", "post_ssq_total"]].isna().any().any():
        raise ValueError("Missing questionnaire for a session")
    sessions["high_risk"] = sessions.post_ssq_total.gt(HIGH_RISK_THRESHOLD).astype(int)
    sessions["high_risk_legacy"] = sessions.post_ssq_total_legacy.gt(
        HIGH_RISK_THRESHOLD).astype(int)
    return sessions.sort_values(["cohort", "participant_id", "session_number"]).reset_index(drop=True)


def main():
    sessions = build_sessions_with_kennedy()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    sessions.to_csv(OUTPUT, index=False)
    print(f"Saved {len(sessions)} sessions to {OUTPUT.relative_to(ROOT)}; "
          f"Kennedy high-risk {sessions.high_risk.sum()}, legacy {sessions.high_risk_legacy.sum()}")
    return sessions


if __name__ == "__main__":
    main()
