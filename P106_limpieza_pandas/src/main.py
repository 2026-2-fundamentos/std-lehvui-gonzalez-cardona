import re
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
        return pd.NA
    return re.sub(r"\s+", " ", str(value)).strip()


def _clean_city(value):
    if _is_missing(value):
        return pd.NA
    return CITY_BY_KEY.get(_key(value), str(value).strip())


def _clean_email(value):
    if _is_missing(value):
        return pd.NA
    text = str(value).strip()
    return text if EMAIL_PATTERN.match(text) else pd.NA


def _parse_date(value):
    if _is_missing(value):
        return pd.NaT

    text = re.sub(r"[./]", "-", str(value).strip())
    parts = text.split("-")
    if len(parts) != 3:
        return pd.NaT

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
        return pd.Timestamp(year=year, month=month, day=day)
    except ValueError:
        return pd.NaT


def _parse_amount(value):
    if _is_missing(value):
        return pd.NA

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
        return pd.NA

    if negative:
        number = -number
    return number * multiplier


def _parse_discount(value):
    if _is_missing(value):
        return pd.NA

    text = str(value).replace("%", "").replace(" ", "").strip()
    try:
        number = float(text)
    except ValueError:
        return pd.NA

    return number / 100 if number > 1 else number


def _parse_weight(value):
    if _is_missing(value):
        return pd.NA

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
        return pd.NA


def _parse_units(value):
    if _is_missing(value):
        return pd.NA
    try:
        return int(float(str(value).replace(",", ".").strip()))
    except ValueError:
        return pd.NA


def main():
    sales = pd.read_csv(DATA_FILE, dtype=str, keep_default_na=False)
    sales = sales.rename(columns={column: _clean_header(column) for column in sales.columns})
    sales = sales[COLUMNS].drop_duplicates()

    cleaned = pd.DataFrame(
        {
            "supplier_id": sales["supplier_id"].map(lambda value: str(value).strip().zfill(4)),
            "supplier": sales["supplier"].map(_clean_supplier),
            "country": "COL",
            "city": sales["city"].map(_clean_city),
            "purchase_date": sales["purchase_date"].map(_parse_date),
            "amount": sales["amount"].map(_parse_amount),
            "discount": sales["discount"].map(_parse_discount),
            "weight": sales["weight"].map(_parse_weight),
            "units": sales["units"].map(_parse_units).astype("Int64"),
            "unit_price": sales["unit_price"].map(_parse_amount),
            "contact_email": sales["contact_email"].map(_clean_email),
        }
    )

    SUBMISSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(SUBMISSION_FILE, index=False)


if __name__ == "__main__":
    main()
