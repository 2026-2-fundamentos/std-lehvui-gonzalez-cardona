from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    drivers = pd.read_csv(DATA_DIR / "drivers.csv")
    timesheet = pd.read_csv(DATA_DIR / "timesheet.csv")

    certified = drivers[drivers["certified"].astype(str).str.upper() == "Y"]
    merged = timesheet.merge(
        certified[["driverId", "name", "location", "wage-plan"]],
        on="driverId",
        how="inner",
    )

    totals = (
        merged.groupby(
            ["driverId", "name", "location", "wage-plan"], as_index=False
        )
        .agg(
            total_hours=("hours-logged", "sum"),
            total_miles=("miles-logged", "sum"),
            weeks_reported=("week", "nunique"),
        )
        .sort_values("driverId")
    )
    totals.to_csv(SUBMISSION_DIR / "certified_driver_totals.csv", index=False)

    return totals


if __name__ == "__main__":
    print(main())
