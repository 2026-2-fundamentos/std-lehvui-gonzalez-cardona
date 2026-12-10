import json

from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
THRESHOLDS = [round(value / 20, 2) for value in range(1, 20)]


def _calibration_summary(frame: pd.DataFrame) -> pd.DataFrame:
    edges = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    labels = [f"{edges[i]:.1f}-{edges[i + 1]:.1f}" for i in range(len(edges) - 1)]
    bins = pd.cut(
        frame["default_probability"],
        bins=edges,
        labels=labels,
        include_lowest=True,
    )
    summary = (
        frame.assign(bin=bins)
        .groupby("bin", observed=True)
        .agg(
            applications=("application_id", "count"),
            mean_predicted=("default_probability", "mean"),
            observed_default_rate=("observed_default", "mean"),
        )
        .reset_index()
    )
    summary["calibration_gap"] = (
        summary["mean_predicted"] - summary["observed_default_rate"]
    )
    return summary


def _group_review(frame: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    working = frame.assign(
        selected=(frame["default_probability"] >= threshold).astype(int)
    )
    review = (
        working.groupby("sex")
        .agg(
            applications=("application_id", "count"),
            mean_predicted=("default_probability", "mean"),
            observed_default_rate=("observed_default", "mean"),
            selection_rate=("selected", "mean"),
        )
        .reset_index()
    )
    return review


def _threshold_tradeoff(frame: pd.DataFrame) -> pd.DataFrame:
    observed = frame["observed_default"].to_numpy()
    probability = frame["default_probability"].to_numpy()
    rows = []
    for threshold in THRESHOLDS:
        selected = probability >= threshold
        selected_count = int(selected.sum())
        true_positive = int((selected & (observed == 1)).sum())
        false_positive = int((selected & (observed == 0)).sum())
        true_negative = int((~selected & (observed == 0)).sum())
        false_negative = int((~selected & (observed == 1)).sum())
        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive)
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative)
            else 0.0
        )
        specificity = (
            true_negative / (true_negative + false_positive)
            if (true_negative + false_positive)
            else 0.0
        )
        rows.append(
            {
                "threshold": threshold,
                "selected_count": selected_count,
                "selection_rate": selected_count / len(frame),
                "precision": precision,
                "recall": recall,
                "specificity": specificity,
                "true_positive": true_positive,
                "false_positive": false_positive,
                "false_negative": false_negative,
            }
        )
    return pd.DataFrame(rows)


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = pd.read_csv(DATA_DIR / "risk_predictions.csv")

    calibration = _calibration_summary(frame)
    calibration.to_csv(SUBMISSION_DIR / "calibration_summary.csv", index=False)

    group_review = _group_review(frame)
    group_review.to_csv(SUBMISSION_DIR / "group_review.csv", index=False)

    tradeoff = _threshold_tradeoff(frame)
    tradeoff.to_csv(SUBMISSION_DIR / "threshold_tradeoff.csv", index=False)

    summary = {
        "applications": int(len(frame)),
        "observed_default_rate": float(frame["observed_default"].mean()),
        "mean_predicted_probability": float(
            frame["default_probability"].mean()
        ),
        "thresholds_evaluated": THRESHOLDS,
    }
    with (SUBMISSION_DIR / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    return tradeoff


if __name__ == "__main__":
    print(main())
