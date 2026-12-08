import hashlib
from pathlib import Path

import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
RAW_FILE = ACTIVITY_DIR / "data" / "raw.csv"
SUBMISSION_FILE = ACTIVITY_DIR / "submission" / "anonymized.csv"

REGION_BY_CITY = {
    "Bogotá": "Andina",
    "Medellín": "Andina",
    "Envigado": "Andina",
    "Bello": "Andina",
    "Rionegro": "Andina",
    "Manizales": "Andina",
    "Pereira": "Andina",
    "Bucaramanga": "Andina",
    "Itagüí": "Andina",
    "Cali": "Pacífica",
    "Barranquilla": "Caribe",
    "Cartagena": "Caribe",
}

OCCUPATION_GROUP = {
    "Comerciante": "Comercio y oficios",
    "Técnico electricista": "Comercio y oficios",
    "Enfermera": "Salud y educación",
    "Médico": "Salud y educación",
    "Docente": "Salud y educación",
    "Abogada": "Servicios profesionales",
    "Contadora": "Servicios profesionales",
    "Administradora": "Servicios profesionales",
    "Analista financiera": "Servicios profesionales",
    "Ingeniero de sistemas": "Tecnología y diseño",
    "Diseñadora gráfica": "Tecnología y diseño",
    "Arquitecta": "Tecnología y diseño",
}


def _customer_id(document_id):
    digest = hashlib.sha256(str(document_id).encode("utf-8")).hexdigest()
    return f"CUST-{digest[:12].upper()}"


def _age_group(age):
    start = int(age) // 10 * 10
    return f"{start}-{start + 9}"


def _mask_card(card):
    return "********" + str(card).zfill(12)[-4:]


def main():
    raw = pd.read_csv(RAW_FILE)

    anonymized = pd.DataFrame(
        {
            "loyalty_card_number": raw["loyalty_card_number"].map(_mask_card),
            "annual_spend": raw["annual_spend"],
            "customer_id": raw["document_id"].map(_customer_id),
            "age_group": raw["age"].map(_age_group),
            "region": raw["city"].map(REGION_BY_CITY),
            "occupation_group": raw["occupation"].map(OCCUPATION_GROUP),
        }
    )

    SUBMISSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    anonymized.to_csv(SUBMISSION_FILE, index=False)


if __name__ == "__main__":
    main()
