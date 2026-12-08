def pregunta_05():
    """
    Para cada letra de la primera columna (`letter`), encuentre el valor
    máximo y el valor mínimo de la segunda columna (`value`). Retorne una lista
    de tuplas `(letra, máximo, mínimo)` ordenada alfabéticamente por la letra.

    Ejemplo del formato de la respuesta:

        [("A", 9, 2), ("B", 9, 1), ...]
    """

    import csv
    import gzip

    maxima = {}
    minima = {}
    with gzip.open("data/data.csv.gz", "rt", encoding="utf-8", newline="") as file:
        for row in csv.reader(file, delimiter="\t"):
            letter, value = row[0], int(row[1])
            maxima[letter] = max(maxima.get(letter, value), value)
            minima[letter] = min(minima.get(letter, value), value)

    return [(letter, maxima[letter], minima[letter]) for letter in sorted(maxima)]
