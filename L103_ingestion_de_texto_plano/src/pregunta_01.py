def pregunta_01():
    """
    El archivo `data/clusters_report.txt` es un reporte de clústeres de
    palabras clave pensado para ser leído por una persona, no por un programa:
    los encabezados ocupan varias líneas, las columnas están alineadas con
    espacios y la lista de palabras clave de un clúster continúa en las líneas
    siguientes.

    Su tarea es convertir ese reporte en un DataFrame de Pandas con una fila
    por clúster y las columnas:

    - `cluster`: número del clúster, como entero.
    - `cantidad_de_palabras_clave`: como entero.
    - `porcentaje_de_palabras_clave`: como número decimal; por ejemplo, el
      texto `15,9 %` debe quedar como `15.9`.
    - `principales_palabras_clave`: todas las palabras clave del clúster en un
      solo texto, separadas por una coma y un único espacio.

    Retorne el DataFrame.

    Ejemplo del formato de la respuesta (se omite la última columna):

           cluster  cantidad_de_palabras_clave  porcentaje_de_palabras_clave
        0        1                         105                          15.9
        1        2                         102                          15.4
        ...
    """

    import re
    from pathlib import Path

    import pandas as pd

    lines = Path("data/clusters_report.txt").read_text(encoding="utf-8").splitlines()
    pattern = re.compile(r"^\s*(\d+)\s+(\d+)\s+([\d,]+)\s*%\s*(.*)$")

    rows = []
    current = None
    for line in lines:
        match = pattern.match(line)
        if match:
            if current is not None:
                rows.append(current)
            current = {
                "cluster": int(match.group(1)),
                "cantidad_de_palabras_clave": int(match.group(2)),
                "porcentaje_de_palabras_clave": float(
                    match.group(3).replace(",", ".")
                ),
                "words": [match.group(4)],
            }
        elif current is not None and line.strip():
            current["words"].append(line.strip())

    if current is not None:
        rows.append(current)

    for row in rows:
        text = re.sub(r"\s+", " ", " ".join(row.pop("words"))).strip()
        text = text.rstrip(".").strip()
        keywords = [keyword.strip() for keyword in text.split(",") if keyword.strip()]
        row["principales_palabras_clave"] = ", ".join(keywords)

    return pd.DataFrame(rows)[
        [
            "cluster",
            "cantidad_de_palabras_clave",
            "porcentaje_de_palabras_clave",
            "principales_palabras_clave",
        ]
    ]
