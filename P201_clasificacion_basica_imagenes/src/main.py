import json
import joblib

from pathlib import Path
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SUBMISSION_DIR = Path("submission")


def main() -> tuple[Pipeline, dict]:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    digits = load_digits()
    x_train, x_test, y_train, y_test = train_test_split(
        digits.data,
        digits.target,
        test_size=0.2,
        random_state=42,
        stratify=digits.target,
    )

    estimator = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                MLPClassifier(
                    hidden_layer_sizes=(128,),
                    activation="relu",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )
    estimator.fit(x_train, y_train)

    predictions = estimator.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro")),
        "n_train": int(len(x_train)),
        "n_test": int(len(x_test)),
        "n_features": int(digits.data.shape[1]),
        "classes": [int(value) for value in digits.target_names],
    }

    joblib.dump(estimator, SUBMISSION_DIR / "estimator.pkl")
    (SUBMISSION_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )

    return estimator, metrics
