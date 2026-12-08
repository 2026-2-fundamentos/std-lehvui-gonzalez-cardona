import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
SUMMARY_FILE = ACTIVITY_DIR / "submission" / "summary.csv"
TOP_DRIVERS_FILE = ACTIVITY_DIR / "submission" / "top10_drivers.png"

QUERY = """
    SELECT
        timesheet.driverId AS driver_id,
        SUM(timesheet."hours-logged") AS hours_logged,
        SUM(timesheet."miles-logged") AS miles_logged,
        drivers.name AS name
    FROM timesheet
    JOIN drivers ON drivers.driverId = timesheet.driverId
    GROUP BY timesheet.driverId, drivers.name
"""


def main():

    drivers = pd.read_csv(ACTIVITY_DIR / "data" / "drivers.csv")
    timesheet = pd.read_csv(ACTIVITY_DIR / "data" / "timesheet.csv")

    connection = sqlite3.connect(":memory:")
    try:
        drivers.to_sql("drivers", connection, index=False)
        timesheet.to_sql("timesheet", connection, index=False)
        summary = pd.read_sql_query(QUERY, connection)
    finally:
        connection.close()

    SUMMARY_FILE.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(SUMMARY_FILE, index=False)

    top10 = summary.sort_values("miles_logged", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(top10["name"], top10["miles_logged"])
    ax.set_title("Top 10 drivers por millas registradas")
    ax.set_xlabel("Conductor")
    ax.set_ylabel("Millas registradas")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(TOP_DRIVERS_FILE)
    plt.close(fig)


if __name__ == "__main__":
    main()
