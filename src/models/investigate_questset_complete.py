
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

DATA = Path("data/processed/questset_second_generation_features.csv")
OOF = Path("results/tables/questset_temporal_rotation_oof.csv")
OUT = Path("results/tables")
OUT.mkdir(parents=True, exist_ok=True)

KEYS = ["participant_id", "session_number"]
TARGET = "post_ssq_total"
MODELS = ["baseline", "combined", "temporal_rotation"]

ROTATION = [
    "3min_angular_velocity_std_temporal_range",
    "3min_angular_velocity_std_temporal_std",
]

def heading(text):
    print("\n" + "=" * 72)
    print(text)
    print("=" * 72)

def show(df, decimals=3):
    print(df.round(decimals).to_string())

def main():
    data = pd.read_csv(DATA)
    data = data[data["window"] == "3min"].copy()

    pred = pd.read_csv(OOF)

    assert len(data) == 120
    assert len(pred) == 360
    assert not data.duplicated(KEYS).any()
    assert not pred.duplicated(KEYS + ["model"]).any()

    data["risk"] = (data[TARGET] > 30).astype(int)

    assert data["risk"].sum() == 22

    heading("1. DATA AND PREDICTION VALIDATION")
    print("Sessions:", len(data))
    print("Participants:", data.participant_id.nunique())
    print("High-risk:", data.risk.sum())
    print("Low-risk:", len(data) - data.risk.sum())
    print("Models:", sorted(pred.model.unique()))

    labels = pred.merge(
        data[KEYS + ["risk"]],
        on=KEYS,
        validate="many_to_one",
    )
    assert len(labels) == 360
    assert (labels.actual == labels.risk).all()
    assert np.isfinite(labels.probability).all()

    heading("2. BETWEEN-SESSION SYMPTOM CARRYOVER")

    first = data[data.session_number == 1][
        ["participant_id", "game_name",
         "pre_ssq_total", "post_ssq_total"]
    ].rename(columns={
        "game_name": "first_game",
        "pre_ssq_total": "first_pre",
        "post_ssq_total": "first_post",
    })

    second = data[data.session_number == 2][
        ["participant_id", "game_name",
         "pre_ssq_total", "post_ssq_total"]
    ].rename(columns={
        "game_name": "second_game",
        "pre_ssq_total": "second_pre",
        "post_ssq_total": "second_post",
    })

    paired = first.merge(
        second, on="participant_id", validate="one_to_one"
    )

    assert len(paired) == 60

    paired["between_session_change"] = (
        paired.second_pre - paired.first_post
    )

    show(paired.groupby("second_game").agg(
        participants=("participant_id", "size"),
        first_post_mean=("first_post", "mean"),
        second_pre_mean=("second_pre", "mean"),
        mean_change=("between_session_change", "mean"),
        median_change=("between_session_change", "median"),
    ))

    print("\nFirst-post vs second-pre:")
    print("Pearson correlation:",
          round(paired.first_post.corr(paired.second_pre), 3))
    print("Second pre > first post:",
          int((paired.between_session_change > 0).sum()))
    print("Second pre = first post:",
          int((paired.between_session_change == 0).sum()))
    print("Second pre < first post:",
          int((paired.between_session_change < 0).sum()))

    print("\nForklift played second:")
    show(paired[paired.second_game == "Forklift Simulator"]
         .sort_values("second_pre", ascending=False))

    paired.to_csv(
        OUT / "questset_between_session_audit.csv",
        index=False
    )

    heading("3. GAME AND SESSION-ORDER EFFECTS")

    show(data.groupby(
        ["game_name", "session_number"]
    ).agg(
        sessions=("risk", "size"),
        high_risk=("risk", "sum"),
        mean_pre=("pre_ssq_total", "mean"),
        mean_post=("post_ssq_total", "mean"),
        mean_delta=("delta_ssq_total", "mean"),
    ))

    heading("4. BASELINE SSQ BY GAME AND OUTCOME")

    show(data.groupby(["game_name", "risk"]).agg(
        sessions=("risk", "size"),
        pre_mean=("pre_ssq_total", "mean"),
        pre_median=("pre_ssq_total", "median"),
        post_mean=("post_ssq_total", "mean"),
        delta_mean=("delta_ssq_total", "mean"),
    ))

    heading("5. MODEL COMPARISON AT EQUAL RECALL")

    flags = []

    for model in MODELS:
        p = pred[pred.model == model].copy()
        p = p.sort_values(
            ["probability", "participant_id", "session_number"],
            ascending=[False, True, True],
            kind="mergesort",
        ).reset_index(drop=True)

        positives = np.flatnonzero(p.actual.to_numpy() == 1)
        rank = int(positives[20])
        cutoff = float(p.loc[rank, "probability"])

        # Retrospective ranking: select through the 21st
        # positive. Not a deployable decision threshold.
        p["flagged"] = False
        p.loc[:rank, "flagged"] = True

        tp = int((p.flagged & (p.actual == 1)).sum())
        fp = int((p.flagged & (p.actual == 0)).sum())

        print(f"\n{model}")
        print("ROC-AUC:", round(
            roc_auc_score(p.actual, p.probability), 4
        ))
        print("PR-AUC:", round(
            average_precision_score(p.actual, p.probability), 4
        ))
        print("Diagnostic cutoff:", round(cutoff, 5))
        print("True positives:", tp)
        print("False positives:", fp)
        print("Precision:", round(tp / (tp + fp), 4))
        print("Recall:", round(tp / 22, 4))

        show(p.groupby("game_name").apply(
            lambda g: pd.Series({
                "TP": int(
                    (g.flagged & (g.actual == 1)).sum()
                ),
                "FP": int(
                    (g.flagged & (g.actual == 0)).sum()
                ),
                "negatives": int((g.actual == 0).sum()),
            }),
            include_groups=False
        ))

        flags.append(
            p[KEYS + ["model", "actual",
                      "probability", "flagged"]]
        )

    flags = pd.concat(flags, ignore_index=True)

    flags.to_csv(
        OUT / "questset_model_flags_equal_recall.csv",
        index=False,
    )

    heading("6. FALSE-POSITIVE OVERLAP")

    wide = flags.pivot(
        index=KEYS,
        columns="model",
        values="flagged"
    ).reset_index()

    wide = wide.merge(
        data[KEYS + [
            "game_name", "risk",
            "pre_ssq_total", "post_ssq_total"
        ]],
        on=KEYS,
        validate="one_to_one",
    )

    low = wide[wide.risk == 0].copy()
    low["models_flagging"] = (
        low[MODELS].sum(axis=1)
    )

    show(low.groupby("game_name").agg(
        low_risk=("risk", "size"),
        all_three=("models_flagging", lambda x: (x == 3).sum()),
        any_model=("models_flagging", lambda x: (x >= 1).sum()),
        none=("models_flagging", lambda x: (x == 0).sum()),
    ))

    print("\nFalse positives shared by all three:",
          int((low.models_flagging == 3).sum()))

    print("Baseline-only flags:",
          int((low.baseline &
               ~low.combined &
               ~low.temporal_rotation).sum()))

    print("Combined-only flags:",
          int((low.combined &
               ~low.baseline &
               ~low.temporal_rotation).sum()))

    low.to_csv(
        OUT / "questset_false_positive_overlap.csv",
        index=False,
    )

    heading("7. FORKLIFT ERROR ANALYSIS")

    forklift = data[
        data.game_name == "Forklift Simulator"
    ].copy()

    forklift = forklift.merge(
        flags.pivot(
            index=KEYS,
            columns="model",
            values="probability",
        ).reset_index(),
        on=KEYS,
        validate="one_to_one",
    )

    print("Sessions:", len(forklift))
    print("High-risk:", int(forklift.risk.sum()))

    for model in MODELS:
        print(
            model, "within-game ROC-AUC:",
            round(roc_auc_score(
                forklift.risk, forklift[model]
            ), 4)
        )

    cols = [
        "participant_id", "session_number",
        "pre_ssq_total", "post_ssq_total",
        "risk", "baseline", "combined",
        "temporal_rotation",
    ] + ROTATION

    show(forklift[cols].sort_values(
        "post_ssq_total", ascending=False
    ), 4)

    forklift[cols].to_csv(
        OUT / "questset_forklift_error_details.csv",
        index=False,
    )

    heading("8. ROTATION SIGNAL AND OUTLIERS")

    for feature in ROTATION:
        print("\n", feature)

        show(forklift.groupby("risk")[feature].agg(
            ["count", "mean", "median", "min", "max"]
        ))

        print("Highest five recordings:")
        show(forklift[
            ["participant_id", "risk", "post_ssq_total", feature]
        ].sort_values(feature, ascending=False).head(5), 4)

        high = forklift.loc[
            forklift.risk == 1, feature
        ].dropna().sort_values()

        low_group = forklift.loc[
            forklift.risk == 0, feature
        ].dropna()

        if len(high) >= 3:
            print("High-risk mean without top two:",
                  round(float(high.iloc[:-2].mean()), 4))
            print("Low-risk mean:",
                  round(float(low_group.mean()), 4))

    heading("9. PARTICIPANT CHARACTERISTICS")

    for feature in [
        "age", "gender",
        "vr_experience", "gaming_experience",
        "game_speed", "order",
    ]:
        print("\nFeature:", feature)
        print("Unique values:", data[feature].nunique())

        if feature == "age":
            show(data.groupby("risk")[feature].agg(
                ["count", "mean", "median", "min", "max"]
            ))
        else:
            table = pd.crosstab(
                data[feature].astype(str),
                data.risk,
            )
            table.columns = ["low_risk", "high_risk"]
            table["total"] = table.sum(axis=1)
            table["positive_rate"] = (
                table.high_risk / table.total
            )
            show(table.sort_values(
                "total", ascending=False
            ).head(20))

    heading("10. DATA LEAKAGE AND STUDY LIMITATIONS")

    print("Post-SSQ is the outcome label.")
    print("Delta-SSQ must never be a model input.")
    print("First-session outcomes are only known before")
    print("the second session if the study protocol permits.")
    print("Grouping by participant is mandatory.")
    print("Retrospective thresholds are diagnostic only.")
    print("Repeated exploration creates selection bias.")
    print("Incomplete Questset sessions require")
    print("separate selection-bias investigation.")
    print("All claims require external or fresh validation.")

    heading("INVESTIGATION COMPLETE")
    print("Saved reports under:", OUT.resolve())


if __name__ == "__main__":
    main()
