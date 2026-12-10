import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
FEATURES = [
    "Cylinders",
    "Displacement",
    "Horsepower",
    "Weight",
    "Acceleration",
    "Model Year",
    "Origin",
]
TARGET = "MPG"


def _base_preprocessor() -> ColumnTransformer:
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", numeric, FEATURES)],
        remainder="drop",
    )


def _flexible_preprocessor() -> ColumnTransformer:
    flexible = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[("numeric", flexible, FEATURES)],
        remainder="drop",
    )


def _metrics(y_true, y_pred) -> dict:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = pd.read_csv(DATA_DIR / "auto_mpg.csv")
    x = frame[FEATURES]
    y = frame[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
    )

    features_preprocessor = _base_preprocessor()
    features_preprocessor.fit(x_train)
    joblib.dump(features_preprocessor, SUBMISSION_DIR / "features_preprocessor.pkl")

    flexible_features_preprocessor = _flexible_preprocessor()
    flexible_features_preprocessor.fit(x_train)
    joblib.dump(
        flexible_features_preprocessor,
        SUBMISSION_DIR / "flexible_features_preprocessor.pkl",
    )

    x_train_base = features_preprocessor.transform(x_train)
    x_test_base = features_preprocessor.transform(x_test)
    x_train_flexible = flexible_features_preprocessor.transform(x_train)
    x_test_flexible = flexible_features_preprocessor.transform(x_test)

    linear_flexible_model = LinearRegression()
    linear_flexible_model.fit(x_train_flexible, y_train)
    joblib.dump(linear_flexible_model, SUBMISSION_DIR / "linear_flexible_model.pkl")

    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=5000,
        random_state=42,
    )
    mlp.fit(x_train_base, y_train)
    joblib.dump(mlp, SUBMISSION_DIR / "mlp.pkl")

    comparison = pd.DataFrame(
        [
            {"model": "linear_flexible", **_metrics(y_test, linear_flexible_model.predict(x_test_flexible))},
            {"model": "mlp", **_metrics(y_test, mlp.predict(x_test_base))},
        ]
    )
    comparison.to_csv(SUBMISSION_DIR / "model_comparison.csv", index=False)

    return comparison
