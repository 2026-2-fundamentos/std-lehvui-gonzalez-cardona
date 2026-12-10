from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
CONFIDENCE_LEVELS = (0.50, 0.80, 0.95, 0.99)


def _allocate(cells: pd.DataFrame, score: pd.Series, budget: int) -> pd.Series:
    allocation = pd.Series(0, index=cells.index, dtype=int)
    ranked = score.sort_values(ascending=False)
    for index in ranked.index[:budget]:
        allocation[index] = 1
    return allocation


def _posterior_after_failure(
    cells: pd.DataFrame, allocation: pd.Series
) -> pd.Series:
    weights = cells["prior_probability"] * (
        1 - allocation * cells["detection_probability"]
    )
    return weights / weights.sum()


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    cells = pd.read_csv(DATA_DIR / "search_cells.csv")
    rounds = pd.read_csv(DATA_DIR / "search_rounds.csv")

    budget = int(rounds.loc[0, "budget_units"])
    prior_score = cells["prior_probability"] * cells["detection_probability"]

    first_allocation = _allocate(cells, prior_score, budget)
    posterior = _posterior_after_failure(cells, first_allocation)
    posterior_score = posterior * cells["detection_probability"]

    second_allocation = _allocate(cells, posterior_score, budget)

    search_plan = cells[
        ["cell_id", "x_km", "y_km", "prior_probability", "detection_probability"]
    ].copy()
    search_plan["posterior_probability"] = posterior
    search_plan["search_effort"] = second_allocation
    search_plan["expected_detection"] = (
        posterior * cells["detection_probability"] * second_allocation
    )
    search_plan = search_plan.sort_values(
        "expected_detection", ascending=False
    ).reset_index(drop=True)
    search_plan.to_csv(SUBMISSION_DIR / "search_plan.csv", index=False)

    ranked = posterior.sort_values(ascending=False)
    cumulative = ranked.cumsum()
    decision_boundary = pd.DataFrame(
        {
            "priority": range(1, len(ranked) + 1),
            "cell_id": ranked.index.map(cells["cell_id"]),
            "posterior_probability": ranked.to_numpy(),
            "cumulative_probability": cumulative.to_numpy(),
        }
    )
    decision_boundary["budget_units_needed"] = decision_boundary["priority"]

    def _level_reached(value: float) -> float:
        reached = [level for level in CONFIDENCE_LEVELS if value >= level]
        return max(reached) if reached else 0.0

    decision_boundary["confidence_level_reached"] = decision_boundary[
        "cumulative_probability"
    ].map(_level_reached)
    decision_boundary.to_csv(
        SUBMISSION_DIR / "decision_boundary.csv", index=False
    )

    plan_comparison = pd.DataFrame(
        [
            {
                "strategy": "prior_probability",
                "budget_units": budget,
                "cells_searched": int(first_allocation.sum()),
                "coverage_probability": float(prior_score[first_allocation == 1].sum()),
            },
            {
                "strategy": "posterior_after_round_1",
                "budget_units": budget,
                "cells_searched": int(second_allocation.sum()),
                "coverage_probability": float(
                    posterior_score[second_allocation == 1].sum()
                ),
            },
        ]
    )
    plan_comparison.to_csv(SUBMISSION_DIR / "plan_comparison.csv", index=False)

    figure, axis = plt.subplots(figsize=(8, 7))
    scatter = axis.scatter(
        cells["x_km"],
        cells["y_km"],
        c=posterior,
        s=120 + 1200 * cells["prior_probability"],
        cmap="viridis",
        edgecolors="black",
    )
    for _, row in cells.iterrows():
        axis.annotate(
            row["cell_id"],
            (row["x_km"], row["y_km"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )
    axis.set_xlabel("x (km)")
    axis.set_ylabel("y (km)")
    axis.set_title("Air France 447 search planning (posterior probabilities)")
    axis.grid(True, linestyle="--", alpha=0.4)
    figure.colorbar(scatter, ax=axis, label="posterior probability")
    figure.tight_layout()
    figure.savefig(SUBMISSION_DIR / "search_planning_map.png", dpi=150)
    plt.close(figure)

    return search_plan


if __name__ == "__main__":
    print(main())
