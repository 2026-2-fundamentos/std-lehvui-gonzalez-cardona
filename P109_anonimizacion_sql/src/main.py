import hashlib
import sqlite3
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


def _region(city):
    return REGION_BY_CITY[city]


def _occupation_group(occupation):
    return OCCUPATION_GROUP[occupation]


def main():
    raw = pd.read_csv(RAW_FILE)

    connection = sqlite3.connect(":memory:")
    raw.to_sql("raw", connection, index=False)

    connection.create_function("customer_id", 1, _customer_id)
    connection.create_function("age_group", 1, _age_group)
    connection.create_function("mask_card", 1, _mask_card)
    connection.create_function("region", 1, _region)
    connection.create_function("occupation_group", 1, _occupation_group)

    query = """
        SELECT
            mask_card(loyalty_card_number) AS loyalty_card_number,
            annual_spend AS annual_spend,
            customer_id(document_id) AS customer_id,
            age_group(age) AS age_group,
            region(city) AS region,
            occupation_group(occupation) AS occupation_group
        FROM raw
    """

    anonymized = pd.read_sql_query(query, connection)
    connection.close()

    anonymized = anonymized[
        [
            "loyalty_card_number",
            "annual_spend",
            "customer_id",
            "age_group",
            "region",
            "occupation_group",
        ]
    ]
    SUBMISSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    anonymized.to_csv(SUBMISSION_FILE, index=False)


if __name__ == "__main__":
    main()
