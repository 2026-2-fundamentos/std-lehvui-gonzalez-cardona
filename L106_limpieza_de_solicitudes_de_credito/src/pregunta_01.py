def pregunta_01():
    """
    El archivo `data/solicitudes_de_credito.csv.gz` contiene las solicitudes de
    un programa de crédito, pero llegó sucio: tiene una columna de índice que
    no pertenece a los datos, registros duplicados, registros incompletos y
    valores que representan lo mismo escritos de formas distintas en los
    campos de texto, las fechas, el estrato y el monto.

    Su tarea es limpiarlo y guardar el resultado en
    `submission/solicitudes_de_credito.csv`, usando punto y coma (`;`) como
    separador y sin el índice de Pandas.

    El archivo limpio debe cumplir lo siguiente:

    - Contiene solamente las nueve columnas `sexo`, `tipo_de_emprendimiento`,
      `idea_negocio`, `barrio`, `estrato`, `comuna_ciudadano`,
      `fecha_de_beneficio`, `monto_del_credito` y `línea_credito`, en ese
      orden.
    - Los campos de texto están en minúsculas y sus palabras separadas por
      espacios.
    - `estrato` y `monto_del_credito` son números enteros, sin símbolos ni
      separadores de miles.
    - Todas las fechas de `fecha_de_beneficio` usan un mismo formato, por
      ejemplo `AAAA-MM-DD`.
    - No hay registros incompletos. La única excepción es
      `comuna_ciudadano`: sus valores faltantes son parte de los datos
      originales y deben conservarse.
    - No hay registros duplicados.

    Ejemplo del formato del archivo:

        sexo;tipo_de_emprendimiento;idea_negocio;barrio;estrato;...
        femenino;comercio;almacen de ropa en;los cerros el vergel;2;...
        ...
    """

    import re
    from pathlib import Path

    import pandas as pd

    def clean_text(value):
        if pd.isna(value):
            return pd.NA
        text = str(value).lower().replace("-", " ")
        return re.sub(r"\s+", " ", text).strip()

    def parse_date(value):
        parts = str(value).strip().split("/")
        if len(parts) != 3:
            return pd.NaT
        first, second, third = parts
        if len(first) == 4:
            year, month, day = int(first), int(second), int(third)
        else:
            day, month, year = int(first), int(second), int(third)
        return pd.Timestamp(year=year, month=month, day=day)

    def parse_money(value):
        text = (
            str(value)
            .strip()
            .replace("$", "")
            .replace(",", "")
            .replace(" ", "")
        )
        return int(float(text))

    activity_dir = Path(__file__).resolve().parents[1]
    source_file = activity_dir / "data" / "solicitudes_de_credito.csv.gz"
    output_file = activity_dir / "submission" / "solicitudes_de_credito.csv"

    line_column = "línea_credito"
    text_columns = [
        "sexo",
        "tipo_de_emprendimiento",
        "idea_negocio",
        "barrio",
        line_column,
    ]

    df = pd.read_csv(source_file, sep=";", index_col=0, dtype=str)

    for column in text_columns:
        df[column] = df[column].map(clean_text)

    required_columns = [
        column for column in df.columns if column != "comuna_ciudadano"
    ]
    df = df.dropna(subset=required_columns)

    df["estrato"] = pd.to_numeric(df["estrato"], errors="coerce").astype("Int64")
    df["comuna_ciudadano"] = pd.to_numeric(
        df["comuna_ciudadano"], errors="coerce"
    ).astype("Int64")
    df["fecha_de_beneficio"] = df["fecha_de_beneficio"].map(parse_date)
    df["monto_del_credito"] = df["monto_del_credito"].map(parse_money)

    df = df.drop_duplicates()

    df["fecha_de_beneficio"] = df["fecha_de_beneficio"].dt.strftime("%Y-%m-%d")

    columns = [
        "sexo",
        "tipo_de_emprendimiento",
        "idea_negocio",
        "barrio",
        "estrato",
        "comuna_ciudadano",
        "fecha_de_beneficio",
        "monto_del_credito",
        line_column,
    ]
    df = df[columns]

    output_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_file, sep=";", index=False)
