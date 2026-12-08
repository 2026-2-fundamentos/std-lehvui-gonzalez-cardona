import re
import sqlite3
import unicodedata
from pathlib import Path

import pandas as pd

ACTIVITY_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = ACTIVITY_DIR / "data" / "ventas.csv"
SUBMISSION_FILE = ACTIVITY_DIR / "submission" / "ventas.csv"

COLUMNS = [
    "supplier_id",
    "supplier",
    "country",
    "city",
    "purchase_date",
    "amount",
    "discount",
    "weight",
    "units",
    "unit_price",
    "contact_email",
]

CITY_BY_KEY = {
    "bogota": "Bogotá",
    "medellin": "Medellín",
    "sopo": "Sopó",
    "tenjo": "Tenjo",
}

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MISSING_VALUES = {"", "N/A", "NA", "NAN", "NONE"}


def _clean_header(name):
    name = str(name).replace("\ufeff", "").strip().lower()
    return re.sub(r"\s+", "_", name)


def _is_missing(value):
    if value is None or pd.isna(value):
        return True
    return str(value).strip().upper() in MISSING_VALUES


def _key(value):
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"\s+", " ", text).strip().lower()


def _clean_supplier(value):
    if _is_missing(value):
        return None
    return re.sub(r"\s+", " ", str(value)).strip()


def _clean_city(value):
    if _is_missing(value):
        return None
    return CITY_BY_KEY.get(_key(value), str(value).strip())


def _clean_email(value):
    if _is_missing(value):
        return None
    text = str(value).strip()
    return text if EMAIL_PATTERN.match(text) else None


def _parse_date(value):
    if _is_missing(value):
        return None

    text = re.sub(r"[./]", "-", str(value).strip())
    parts = text.split("-")
    if len(parts) != 3:
        return None

    try:
        if len(parts[0]) == 4:
            year, month, day = int(parts[0]), int(parts[1]), int(parts[2])
        else:
            first, second, year_text = int(parts[0]), int(parts[1]), int(parts[2])
            year = year_text + 2000 if year_text < 100 else year_text
            if first > 12 >= second:
                day, month = first, second
            elif second > 12 >= first:
                month, day = first, second
            else:
                day, month = first, second
        return pd.Timestamp(year=year, month=month, day=day).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _parse_amount(value):
    if _is_missing(value):
        return None

    text = re.sub(r"(?i)cop", "", str(value))
    text = text.replace("$", "").replace(" ", "").strip()

    multiplier = 1
    if text.upper().endswith("K"):
        multiplier = 1000
        text = text[:-1]

    negative = text.startswith("-")
    text = text.lstrip("-")

    if "," in text and "." in text:
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        groups = text.split(",")
        if len(groups) == 2 and len(groups[1]) == 2:
            text = text.replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "." in text:
        groups = text.split(".")
        if len(groups) > 2:
            if len(groups[-1]) == 2:
                text = "".join(groups[:-1]) + "." + groups[-1]
            else:
                text = "".join(groups)
        elif len(groups[1]) == 3:
            text = groups[0] + groups[1]

    try:
        number = float(text)
    except ValueError:
        return None

    if negative:
        number = -number
    return float(number * multiplier)


def _parse_discount(value):
    if _is_missing(value):
        return None

    text = str(value).replace("%", "").replace(" ", "").strip()
    try:
        number = float(text)
    except ValueError:
        return None

    return float(number / 100 if number > 1 else number)


def _parse_weight(value):
    if _is_missing(value):
        return None

    text = str(value).strip().lower().replace(" ", "").replace(",", ".")
    multiplier = 1.0
    if text.endswith("kg"):
        text = text[:-2]
    elif text.endswith("g"):
        text = text[:-1]
        multiplier = 0.001
    elif text.endswith("ton"):
        text = text[:-3]
        multiplier = 1000.0

    try:
        return float(text) * multiplier
    except ValueError:
        return None


def _parse_units(value):
    if _is_missing(value):
        return None
    try:
        return int(float(str(value).replace(",", ".").strip()))
    except ValueError:
        return None


def main():
    raw = pd.read_csv(DATA_FILE, dtype=str, keep_default_na=False)
    raw = raw.rename(columns={column: _clean_header(column) for column in raw.columns})

    connection = sqlite3.connect(":memory:")
    raw[COLUMNS].to_sql("ventas_raw", connection, index=False)

    connection.create_function("clean_supplier", 1, _clean_supplier)
    connection.create_function("clean_city", 1, _clean_city)
    connection.create_function("clean_email", 1, _clean_email)
    connection.create_function("parse_date", 1, _parse_date)
    connection.create_function("parse_amount", 1, _parse_amount)
    connection.create_function("parse_discount", 1, _parse_discount)
    connection.create_function("parse_weight", 1, _parse_weight)
    connection.create_function("parse_units", 1, _parse_units)

    query = """
        SELECT
            printf('%04d', CAST(TRIM(supplier_id) AS INTEGER)) AS supplier_id,
            clean_supplier(supplier) AS supplier,
            'COL' AS country,
            clean_city(city) AS city,
            parse_date(purchase_date) AS purchase_date,
            parse_amount(amount) AS amount,
            parse_discount(discount) AS discount,
            parse_weight(weight) AS weight,
            parse_units(units) AS units,
            parse_amount(unit_price) AS unit_price,
            clean_email(contact_email) AS contact_email
        FROM (SELECT DISTINCT * FROM ventas_raw)
    """

    cleaned = pd.read_sql_query(query, connection)
    connection.close()

    cleaned = cleaned[COLUMNS]
    SUBMISSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(SUBMISSION_FILE, index=False)


if __name__ == "__main__":
    main()
