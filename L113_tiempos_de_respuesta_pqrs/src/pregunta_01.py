import numpy as np
import pandas as pd

from pathlib import Path


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
DAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def _load_channel(path: Path, channel: str) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.drop_duplicates()
    frame["channel"] = channel
    return frame


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = pd.concat(
        [
            _load_channel(DATA_DIR / "historical_requests_letter.csv.gz", "letter"),
            _load_channel(DATA_DIR / "historical_requests_web.csv.gz", "web"),
        ],
        ignore_index=True,
    )

    frame["in_date"] = pd.to_datetime(frame["in_date"])
    frame["out_date"] = pd.to_datetime(frame["out_date"])

    answered = frame["out_date"].notna()
    business_days = np.full(len(frame), np.nan)
    business_days[answered.to_numpy()] = np.busday_count(
        (frame.loc[answered, "in_date"] + pd.Timedelta(days=1)).to_numpy(
            dtype="datetime64[D]"
        ),
        (frame.loc[answered, "out_date"] + pd.Timedelta(days=1)).to_numpy(
            dtype="datetime64[D]"
        ),
    )
    frame["business_days"] = business_days
    frame["calendar_days"] = (frame["out_date"] - frame["in_date"]).dt.days
    frame["on_time"] = answered & (frame["business_days"] <= 15)

    channels = (
        frame.groupby("channel")
        .agg(
            requests=("channel", "size"),
            answered=("out_date", "count"),
            pending=("out_date", lambda values: values.isna().sum()),
            median_business_days=("business_days", "median"),
            on_time_rate=("on_time", "mean"),
        )
        .reset_index()
        .sort_values("channel")
        .reset_index(drop=True)
        [["channel", "requests", "answered", "pending", "median_business_days", "on_time_rate"]]
    )
    channels["on_time_rate"] = channels["on_time_rate"].round(4)

    frame["year"] = frame["in_date"].dt.year
    yearly = (
        frame.groupby(["year", "channel"])
        .agg(
            requests=("channel", "size"),
            pending=("out_date", lambda values: values.isna().sum()),
            on_time_rate=("on_time", "mean"),
        )
        .reset_index()
        .sort_values(["year", "channel"])
        .reset_index(drop=True)
        [["year", "channel", "requests", "pending", "on_time_rate"]]
    )
    yearly["on_time_rate"] = yearly["on_time_rate"].round(4)

    days = (
        frame.groupby("day_name")
        .agg(
            requests=("channel", "size"),
            median_calendar_days=("calendar_days", "median"),
            median_business_days=("business_days", "median"),
        )
        .reindex(DAY_ORDER)
        .rename_axis("day_name")
        .reset_index()
        [["day_name", "requests", "median_calendar_days", "median_business_days"]]
    )

    channels.to_csv(SUBMISSION_DIR / "channel_summary.csv", index=False)
    yearly.to_csv(SUBMISSION_DIR / "yearly_summary.csv", index=False)
    days.to_csv(SUBMISSION_DIR / "entry_day_summary.csv", index=False)

    return channels, yearly, days
