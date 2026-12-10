import json

from pathlib import Path

import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")


def main() -> dict:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = pd.read_csv(DATA_DIR / "sentences.csv.gz")
    x = frame["phrase"].astype(str)
    y = frame["target"]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.9,
        sublinear_tf=True,
    )
    x_train_vectorized = vectorizer.fit_transform(x_train)
    x_test_vectorized = vectorizer.transform(x_test)

    classifier = LogisticRegression(max_iter=2000, random_state=42)
    classifier.fit(x_train_vectorized, y_train)

    predictions = classifier.predict(x_test_vectorized)

    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "n_train": int(x_train.shape[0]),
        "n_test": int(x_test.shape[0]),
        "labels": sorted(y.unique().tolist()),
    }

    joblib.dump(classifier, SUBMISSION_DIR / "clf.pkl")
    joblib.dump(vectorizer, SUBMISSION_DIR / "vectorizer.pkl")

    with (SUBMISSION_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2, ensure_ascii=False)

    return metrics


if __name__ == "__main__":
    print(main())
