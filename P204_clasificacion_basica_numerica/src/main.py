import json

from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")


def _metric_block(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = pd.read_csv(DATA_DIR / "wisc_bc_data.csv")
    feature_columns = [
        column
        for column in frame.columns
        if column not in {"id", "diagnosis"}
    ]

    x = frame[feature_columns]
    y = frame["diagnosis"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    base_estimator = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, random_state=42)),
        ]
    )
    base_estimator.fit(x_train, y_train)
    joblib.dump(base_estimator, SUBMISSION_DIR / "base_estimator.pkl")

    flexible_estimator = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    flexible_estimator.fit(x_train, y_train)
    joblib.dump(flexible_estimator, SUBMISSION_DIR / "flexible_estimator.pkl")

    base_metrics = _metric_block(y_test, base_estimator.predict(x_test))
    flexible_metrics = _metric_block(
        y_test, flexible_estimator.predict(x_test)
    )

    metrics = {
        "base_estimator": base_metrics,
        "flexible_estimator": flexible_metrics,
        "n_train": int(x_train.shape[0]),
        "n_test": int(x_test.shape[0]),
        "features": feature_columns,
    }
    with (SUBMISSION_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    comparison = pd.DataFrame(
        [
            {"model": "base_estimator", **base_metrics},
            {"model": "flexible_estimator", **flexible_metrics},
        ]
    )
    comparison.to_csv(SUBMISSION_DIR / "model_comparison.csv", index=False)

    return comparison


if __name__ == "__main__":
    print(main())
