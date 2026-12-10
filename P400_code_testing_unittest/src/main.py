from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = pd.read_csv(DATA_DIR / "daily_operations.csv")

    totals = (
        frame.groupby("factory_id", as_index=False)
        .agg(
            total_units_produced=("daily_units_produced", "sum"),
            machines=("machine_id", "nunique"),
        )
        .sort_values("factory_id")
    )
    totals.to_csv(SUBMISSION_DIR / "factory_totals.csv", index=False)

    return totals


if __name__ == "__main__":
    print(main())
