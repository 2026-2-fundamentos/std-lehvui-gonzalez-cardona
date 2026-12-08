def main():
    """
    Antes de limpiar o analizar un conjunto de datos, un analista debe
    documentar qué problemas tiene. En este laboratorio usted no va a limpiar
    `data/ventas.csv.gz`: va a construir un reporte de calidad que deje evidencia
    de sus problemas, tal como están en el archivo.

    Lea `data/ventas.csv.gz` sin modificar sus valores. Para trabajar con los
    encabezados, normalícelos: páselos a minúsculas, elimine los espacios al
    inicio y al final (y cualquier marca BOM) y reemplace los espacios
    internos por `_`. Las columnas requeridas son `supplier_id`, `supplier`,
    `country`, `city`, `purchase_date`, `amount`, `discount`, `weight`,
    `units`, `unit_price` y `contact_email`.

    Escriba el reporte en `submission/data_quality_report.json` con estas
    claves:

    - `row_count`: cantidad de filas de datos.
    - `column_count`: cantidad de columnas.
    - `missing_required_columns`: lista ordenada de columnas requeridas que no
      están en el archivo.
    - `unexpected_columns`: lista ordenada de columnas del archivo que no son
      requeridas.
    - `duplicate_row_count`: cantidad de filas idénticas a una fila anterior.
    - `duplicate_supplier_id_row_count`: cantidad de filas cuyo `supplier_id`
      aparece más de una vez (cuente todas esas filas, no solo las
      repetidas).
    - `missing_value_count_by_column`: diccionario con la cantidad de valores
      faltantes de cada columna. Considere faltantes las celdas vacías y las
      que contienen `N/A`.
    - `invalid_email_count`: cantidad de valores de `contact_email` que no
      tienen la forma `usuario@dominio.extension`.
    - `invalid_unit_count`: cantidad de valores numéricos de `units` que no son
      enteros positivos. Los valores faltantes no se cuentan aquí.
    - `country_values`: lista ordenada de los valores distintos de `country`,
      escritos exactamente como aparecen en el archivo.

    La función también debe retornar el reporte como un diccionario.

    Ejemplo del formato del reporte:

        {
          "row_count": 103,
          "column_count": 11,
          "missing_required_columns": [],
          ...
          "country_values": [" Colombia ", "CO", ...]
        }
    """

    import gzip
    import json
    import re
    from io import StringIO
    from pathlib import Path

    import pandas as pd

    activity_dir = Path(__file__).resolve().parents[1]
    data_file = activity_dir / "data" / "ventas.csv.gz"
    report_file = activity_dir / "submission" / "data_quality_report.json"

    with gzip.open(data_file, "rt", encoding="utf-8-sig") as file:
        content = file.read()

    df = pd.read_csv(StringIO(content), dtype=str, keep_default_na=False)
    df.columns = [
        re.sub(r"\s+", "_", column.strip().lower().replace("\ufeff", ""))
        for column in df.columns
    ]

    required_columns = [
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

    def is_missing(value):
        text = str(value).strip()
        return text == "" or text == "N/A"

    missing_required_columns = sorted(set(required_columns) - set(df.columns))
    unexpected_columns = sorted(set(df.columns) - set(required_columns))

    duplicate_row_count = int(df.duplicated().sum())

    if "supplier_id" in df.columns:
        supplier_counts = df["supplier_id"].value_counts()
        duplicate_supplier_id_row_count = int(
            supplier_counts[supplier_counts > 1].sum()
        )
    else:
        duplicate_supplier_id_row_count = 0

    missing_value_count_by_column = {
        column: int(df[column].map(is_missing).sum()) for column in df.columns
    }

    if "contact_email" in df.columns:
        email_pattern = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
        invalid_email_count = int(
            (~df["contact_email"].str.match(email_pattern)).sum()
        )
    else:
        invalid_email_count = 0

    if "units" in df.columns:
        units = df["units"][~df["units"].map(is_missing)]

        def is_invalid_unit(value):
            try:
                number = float(str(value).strip())
            except ValueError:
                return True
            return not (number > 0 and number.is_integer())

        invalid_unit_count = int(units.map(is_invalid_unit).sum())
    else:
        invalid_unit_count = 0

    if "country" in df.columns:
        country_values = sorted(df["country"].unique().tolist())
    else:
        country_values = []

    report = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_required_columns": missing_required_columns,
        "unexpected_columns": unexpected_columns,
        "duplicate_row_count": duplicate_row_count,
        "duplicate_supplier_id_row_count": duplicate_supplier_id_row_count,
        "missing_value_count_by_column": missing_value_count_by_column,
        "invalid_email_count": invalid_email_count,
        "invalid_unit_count": invalid_unit_count,
        "country_values": country_values,
    }

    report_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return report
