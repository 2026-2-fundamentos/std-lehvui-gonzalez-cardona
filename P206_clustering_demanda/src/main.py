import json

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
RANDOM_STATE = 42


def _load_data() -> pd.DataFrame:
    frame = pd.read_csv(DATA_DIR / "demanda_comercial.csv.gz")
    frame["Fecha"] = pd.to_datetime(frame["Fecha"])
    return frame.sort_values("Fecha").reset_index(drop=True)


def _hour_columns(frame: pd.DataFrame) -> list:
    return [column for column in frame.columns if column.startswith("H")]


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = _load_data()
    hours = _hour_columns(frame)
    demand = frame[hours].to_numpy(dtype=float)
    totals = demand.sum(axis=1)
    profiles = demand / np.where(totals[:, None] == 0, 1.0, totals[:, None])

    selection_rows = []
    best_k = 2
    best_score = -1.0
    for k in range(2, 10):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = model.fit_predict(profiles)
        score = silhouette_score(profiles, labels)
        selection_rows.append(
            {
                "k": k,
                "inertia": float(model.inertia_),
                "silhouette": float(score),
            }
        )
        if score > best_score:
            best_score = score
            best_k = k

    selection = pd.DataFrame(selection_rows)
    selection.to_csv(SUBMISSION_DIR / "cluster-selection.csv", index=False)

    model = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(profiles)

    days = frame[["Fecha"]].copy()
    days["cluster"] = labels
    days["total_demand"] = totals
    days.to_csv(SUBMISSION_DIR / "demanda-comercial-dias.csv", index=False)

    centroids = pd.DataFrame(model.cluster_centers_, columns=hours)
    centroids.insert(0, "cluster", range(best_k))
    centroids["days"] = np.bincount(labels, minlength=best_k)
    centroids["mean_total_demand"] = [
        float(totals[labels == cluster].mean()) if (labels == cluster).any() else 0.0
        for cluster in range(best_k)
    ]
    centroids.to_csv(
        SUBMISSION_DIR / "demanda-comercial-clusters.csv", index=False
    )

    received_index = int(len(frame) - 1)
    received = frame.iloc[[received_index]]
    received_profile = profiles[[received_index]]
    received_cluster = int(model.predict(received_profile)[0])
    received_output = pd.DataFrame(received[hours].to_numpy(), columns=hours)
    received_output.insert(0, "Fecha", received["Fecha"].dt.date.astype(str).to_numpy())
    received_output.insert(1, "cluster_asignado", received_cluster)
    received_output.to_csv(
        SUBMISSION_DIR / "perfil-recibido.csv", index=False
    )

    _plot_total_demand(frame, totals)
    _plot_cluster_profiles(centroids, hours, best_k)
    _plot_example_days(profiles, labels, hours, best_k)

    summary = {
        "days": int(len(frame)),
        "best_k": int(best_k),
        "silhouette": float(best_score),
        "received_cluster": received_cluster,
    }
    with (SUBMISSION_DIR / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    return centroids


def _plot_total_demand(frame: pd.DataFrame, totals: np.ndarray) -> None:
    figure, axis = plt.subplots(figsize=(12, 5))
    axis.plot(frame["Fecha"], totals, color="#1f77b4", linewidth=1)
    axis.set_title("Demanda comercial total por dia")
    axis.set_xlabel("Fecha")
    axis.set_ylabel("Demanda total")
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(SUBMISSION_DIR / "demanda-comercial.png", dpi=120)
    plt.close(figure)


def _plot_cluster_profiles(
    centroids: pd.DataFrame, hours: list, clusters: int
) -> None:
    figure, axis = plt.subplots(figsize=(12, 6))
    x_values = list(range(len(hours)))
    for cluster in range(clusters):
        row = centroids.loc[centroids["cluster"] == cluster, hours].to_numpy()[0]
        axis.plot(x_values, row, label=f"Cluster {cluster}")
    axis.set_xticks(x_values)
    axis.set_xticklabels(hours, rotation=90)
    axis.set_title("Perfiles horarios promedio por cluster")
    axis.set_xlabel("Hora")
    axis.set_ylabel("Participacion de la demanda")
    axis.legend()
    figure.tight_layout()
    figure.savefig(SUBMISSION_DIR / "demanda-comercial-perfiles.png", dpi=120)
    plt.close(figure)


def _plot_example_days(
    profiles: np.ndarray, labels: np.ndarray, hours: list, clusters: int
) -> None:
    figure, axes = plt.subplots(clusters, 1, figsize=(12, 3 * clusters), sharex=True)
    axes = np.atleast_1d(axes)
    x_values = list(range(len(hours)))
    for cluster in range(clusters):
        cluster_indices = np.flatnonzero(labels == cluster)
        example = cluster_indices[0]
        axes[cluster].plot(x_values, profiles[example], color=f"C{cluster}")
        axes[cluster].set_title(f"Ejemplo de dia en el cluster {cluster}")
        axes[cluster].set_ylabel("Participacion")
        axes[cluster].set_xticks(x_values)
        axes[cluster].set_xticklabels(hours, rotation=90)
    figure.tight_layout()
    figure.savefig(
        SUBMISSION_DIR / "demanda-comercial-patrones-ejemplo.png", dpi=120
    )
    plt.close(figure)


if __name__ == "__main__":
    print(main())
