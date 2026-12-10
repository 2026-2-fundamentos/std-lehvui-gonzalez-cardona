import json

from pathlib import Path

import pandas as pd


DATA_DIR = Path("data")
SUBMISSION_DIR = Path("submission")


def _evaluate(frame: pd.DataFrame) -> pd.DataFrame:
    evaluated = frame.copy()
    evaluated["expected_conversions"] = (
        evaluated["contacts"] * evaluated["expected_conversion"]
    )
    evaluated["expected_revenue"] = (
        evaluated["expected_conversions"] * evaluated["net_value_per_conversion"]
    )
    evaluated["total_contact_cost"] = (
        evaluated["contacts"] * evaluated["contact_cost"]
    )
    evaluated["net_value"] = (
        evaluated["expected_revenue"] - evaluated["total_contact_cost"]
    )
    evaluated["within_capacity"] = (
        evaluated["contacts"] <= evaluated["capacity_limit"]
    )
    evaluated["within_safeguard"] = (
        evaluated["high_contact_share"] <= evaluated["max_high_contact_share"]
    )
    evaluated["feasible"] = (
        evaluated["within_capacity"] & evaluated["within_safeguard"]
    )
    return evaluated


def main() -> pd.DataFrame:
    SUBMISSION_DIR.mkdir(exist_ok=True)

    frame = _evaluate(pd.read_csv(DATA_DIR / "policy_options.csv"))

    feasible = frame[frame["feasible"]].copy()
    recommended = feasible.sort_values("net_value", ascending=False).iloc[0]

    brief = pd.DataFrame(
        [
            {
                "policy_id": recommended["policy_id"],
                "policy": recommended["policy"],
                "recommended": True,
                "contacts": int(recommended["contacts"]),
                "expected_conversions": float(
                    recommended["expected_conversions"]
                ),
                "expected_revenue": float(recommended["expected_revenue"]),
                "total_contact_cost": float(recommended["total_contact_cost"]),
                "net_value": float(recommended["net_value"]),
                "high_contact_share": float(recommended["high_contact_share"]),
                "rationale": (
                    "Politica factible con el mayor valor neto esperado; "
                    "respeta la capacidad operativa y la salvaguarda de "
                    "exposicion a clientes de alto contacto."
                ),
            }
        ]
    )
    brief.to_csv(SUBMISSION_DIR / "decision_brief.csv", index=False)

    contract = pd.DataFrame(
        [
            {
                "policy_id": recommended["policy_id"],
                "decision_owner": "Gerencia de Cobranza y Riesgo",
                "decision_cadence": "Mensual",
                "execution_mode": "Lote con revision humana",
                "objective": (
                    "Maximizar el valor neto esperado de la campana de "
                    "contacto respetando las restricciones operativas."
                ),
                "capacity_constraint": (
                    f"Maximo {int(recommended['capacity_limit'])} contactos "
                    "por ciclo."
                ),
                "exposure_safeguard": (
                    "La proporcion de clientes de alto contacto no debe "
                    f"superar {float(recommended['max_high_contact_share']):.2f}."
                ),
                "exception_rule": (
                    "Excluir solicitudes con probabilidad de incumplimiento "
                    "por debajo del umbral operativo y casos marcados por "
                    "el area de riesgo."
                ),
                "review_trigger": (
                    "Revision extraordinaria si el valor neto observado cae "
                    "por debajo del esperado o se incumple una restriccion."
                ),
                "outcome_metric": "Valor neto por ciclo y tasa de conversion.",
            }
        ]
    )
    contract.to_csv(SUBMISSION_DIR / "policy_contract.csv", index=False)

    full_evaluation = frame[
        [
            "policy_id",
            "policy",
            "contacts",
            "expected_conversions",
            "expected_revenue",
            "total_contact_cost",
            "net_value",
            "high_contact_share",
            "within_capacity",
            "within_safeguard",
            "feasible",
        ]
    ]
    full_evaluation.to_csv(
        SUBMISSION_DIR / "policy_evaluation.csv", index=False
    )

    summary = {
        "recommended_policy": recommended["policy_id"],
        "recommended_net_value": float(recommended["net_value"]),
        "feasible_policies": feasible["policy_id"].tolist(),
    }
    with (SUBMISSION_DIR / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)

    return brief


if __name__ == "__main__":
    print(main())
