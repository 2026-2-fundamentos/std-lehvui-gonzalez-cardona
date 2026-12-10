import json

from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")
GRADES = (1, 2, 3)


def _assess(frame: pd.DataFrame) -> pd.DataFrame:
    assessed = frame.copy()
    assessed["expected_value"] = sum(
        assessed[f"grade_{grade}_slots"] * assessed[f"value_grade_{grade}"]
        for grade in GRADES
    )
    assessed["value_per_slot"] = assessed["expected_value"] / assessed["total_slots"]
    assessed["min_constraint_satisfied"] = pd.concat(
        [
            assessed[f"grade_{grade}_slots"] >= assessed["min_slots_per_grade"]
            for grade in GRADES
        ],
        axis=1,
    ).all(axis=1)
    assessed["total_constraint_satisfied"] = (
        assessed[["grade_1_slots", "grade_2_slots", "grade_3_slots"]].sum(axis=1)
        == assessed["total_slots"]
    )
    assessed["feasible"] = (
        assessed["min_constraint_satisfied"] & assessed["total_constraint_satisfied"]
    )
    return assessed


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    source = json.loads(
        (DATA_DIR / "source.json").read_text(encoding="utf-8")
    )
    assessment = _assess(pd.read_csv(DATA_DIR / "policy_options.csv"))

    assessment_columns = [
        "policy_id",
        "policy",
        "grade_1_slots",
        "grade_2_slots",
        "grade_3_slots",
        "expected_value",
        "value_per_slot",
        "min_constraint_satisfied",
        "total_constraint_satisfied",
        "feasible",
    ]
    assessment[assessment_columns].to_csv(
        SUBMISSION_DIR / "policy_assessment.csv", index=False
    )

    feasible = assessment[assessment["feasible"]]
    recommended = feasible.sort_values("expected_value", ascending=False).iloc[0]

    recommendation = pd.DataFrame(
        [
            {
                "policy_id": recommended["policy_id"],
                "policy": recommended["policy"],
                "expected_value": float(recommended["expected_value"]),
                "value_per_slot": float(recommended["value_per_slot"]),
                "grade_1_slots": int(recommended["grade_1_slots"]),
                "grade_2_slots": int(recommended["grade_2_slots"]),
                "grade_3_slots": int(recommended["grade_3_slots"]),
                "rationale": (
                    "Alternativa factible con el mayor valor esperado y que "
                    "respeta el minimo de cupos por grado."
                ),
            }
        ]
    )
    recommendation.to_csv(
        SUBMISSION_DIR / "policy_recommendation.csv", index=False
    )

    contract = {
        "recommended_policy": recommended["policy_id"],
        "recommended_policy_name": recommended["policy"],
        "expected_value": float(recommended["expected_value"]),
        "min_slots_per_grade": int(recommended["min_slots_per_grade"]),
        "total_slots": int(recommended["total_slots"]),
        "feasible_policies": feasible["policy_id"].tolist(),
        "evidence_source": source,
        "decision_rule": (
            "Seleccionar la alternativa factible que maximiza el valor "
            "esperado total, sujeto al minimo de cupos por grado."
        ),
        "review_trigger": (
            "Reevaluar si cambian los valores por grado, los cupos "
            "disponibles o la restriccion de equidad."
        ),
    }
    with (SUBMISSION_DIR / "policy_contract.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(contract, file, indent=2, ensure_ascii=False)

    return recommendation


if __name__ == "__main__":
    print(main())
