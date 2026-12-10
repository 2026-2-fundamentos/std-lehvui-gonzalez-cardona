import json

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
N_CLUSTERS = 5
RANDOM_STATE = 42
TOP_INTERESTS = 5


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = pd.read_csv(DATA_DIR / "snsdata.csv")
    interest_columns = [
        column
        for column in frame.columns
        if column not in {"gradyear", "gender", "age", "friends"}
    ]

    scaler = StandardScaler()
    interest_matrix = scaler.fit_transform(frame[interest_columns])

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=20,
    )
    clusters = model.fit_predict(interest_matrix)

    segmented = frame.copy()
    segmented["cluster"] = clusters
    segmented.to_csv(SUBMISSION_DIR / "segmented.csv", index=False)

    sizes = (
        segmented.groupby("cluster")
        .size()
        .reset_index(name="students")
    )
    sizes["share"] = sizes["students"] / sizes["students"].sum()
    sizes.to_csv(SUBMISSION_DIR / "cluster_sizes.csv", index=False)

    profile_columns = interest_columns + ["friends", "age"]
    profiles = (
        segmented.groupby("cluster")[profile_columns]
        .mean()
        .reset_index()
    )
    profiles.to_csv(SUBMISSION_DIR / "cluster_profiles.csv", index=False)

    gender = segmented.copy()
    gender["gender"] = gender["gender"].fillna("desconocido")
    gender_profiles = (
        gender.groupby(["cluster", "gender"])
        .size()
        .reset_index(name="students")
    )
    gender_profiles["share"] = (
        gender_profiles["students"]
        / gender_profiles.groupby("cluster")["students"].transform("sum")
    )
    gender_profiles.to_csv(
        SUBMISSION_DIR / "gender_profiles.csv", index=False
    )

    gradyear_profiles = (
        segmented.groupby(["cluster", "gradyear"])
        .size()
        .reset_index(name="students")
    )
    gradyear_profiles["share"] = (
        gradyear_profiles["students"]
        / gradyear_profiles.groupby("cluster")["students"].transform("sum")
    )
    gradyear_profiles.to_csv(
        SUBMISSION_DIR / "gradyear_profiles.csv", index=False
    )

    means = segmented.groupby("cluster")[interest_columns].mean()
    rows = []
    for cluster in means.index:
        ordered = means.loc[cluster].sort_values(ascending=False)
        for rank, (interest, value) in enumerate(
            ordered.head(TOP_INTERESTS).items(), start=1
        ):
            rows.append(
                {
                    "cluster": int(cluster),
                    "rank": rank,
                    "interest": interest,
                    "mean_rate": float(value),
                }
            )
    top = pd.DataFrame(rows)
    top.to_csv(SUBMISSION_DIR / "top_interests.csv", index=False)

    summary = {
        "students": int(len(frame)),
        "clusters": int(N_CLUSTERS),
        "interests": len(interest_columns),
        "cluster_sizes": sizes["students"].tolist(),
        "inertia": float(model.inertia_),
    }
    with (SUBMISSION_DIR / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    return profiles


if __name__ == "__main__":
    print(main())
