import json

from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
REQUIRED_COLUMNS = [
    "factory_id",
    "machine_id",
    "daily_units_produced",
    "factory_date",
]
KEY_COLUMNS = ["factory_id", "machine_id", "factory_date"]


def _validate(path: Path) -> dict:
    frame = pd.read_csv(path)
    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in frame.columns
    ]
    errors = []

    if missing_columns:
        errors.append(f"faltan columnas: {', '.join(missing_columns)}")
        return {
            "row_count": int(len(frame)),
            "missing_columns": missing_columns,
            "invalid_dates": 0,
            "negative_production": 0,
            "duplicate_keys": 0,
            "errors": errors,
            "valid": False,
        }

    parsed_dates = pd.to_datetime(frame["factory_date"], errors="coerce")
    invalid_dates = int(parsed_dates.isna().sum())
    negative_production = int((frame["daily_units_produced"] < 0).sum())
    duplicate_keys = int(frame.duplicated(subset=KEY_COLUMNS).sum())

    if invalid_dates:
        errors.append(f"{invalid_dates} fechas invalidas")
    if negative_production:
        errors.append(f"{negative_production} producciones negativas")
    if duplicate_keys:
        errors.append(f"{duplicate_keys} llaves duplicadas")

    return {
        "row_count": int(len(frame)),
        "missing_columns": missing_columns,
        "invalid_dates": invalid_dates,
        "negative_production": negative_production,
        "duplicate_keys": duplicate_keys,
        "errors": errors,
        "valid": not errors,
    }


def main() -> dict:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    datasets = []
    for path in sorted(DATA_DIR.glob("*.csv")):
        expected_valid = not path.name.startswith("invalid_")
        result = _validate(path)
        datasets.append(
            {
                "file": path.name,
                "expected_valid": expected_valid,
                "observed_valid": result["valid"],
                "passed": result["valid"] == expected_valid,
                **result,
            }
        )

    report = {
        "required_columns": REQUIRED_COLUMNS,
        "key_columns": KEY_COLUMNS,
        "datasets": datasets,
        "all_checks_passed": all(item["passed"] for item in datasets),
    }
    with (SUBMISSION_DIR / "validation_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, ensure_ascii=False))
