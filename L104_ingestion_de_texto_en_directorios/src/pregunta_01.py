def pregunta_01():
    """
    Las frases de este laboratorio no están en una tabla, sino en miles de
    archivos de texto organizados en carpetas. Dentro de `data/` hay dos
    carpetas, `train/` y `test/`, y cada una contiene las carpetas
    `negative/`, `neutral/` y `positive/`. Cada archivo `.txt` contiene una
    frase, y la carpeta donde se encuentra indica su sentimiento.

    Su tarea es construir un dataset para cada división y guardarlo en:

    - `submission/train_dataset.csv`
    - `submission/test_dataset.csv`

    Cada archivo debe tener dos columnas: `phrase`, con el texto de la frase,
    y `target`, con el nombre de la carpeta de sentimiento (`negative`,
    `neutral` o `positive`). Recorra las carpetas y los archivos en orden
    alfabético, de modo que el resultado sea siempre el mismo. No guarde el
    índice de Pandas en el CSV.

    Ejemplo del formato de cada archivo:

        phrase,target
        "The real estate company posted a net loss ...",negative
        ...
        "Cardona slowed her vehicle , turned around ...",neutral
        ...
    """

    from pathlib import Path

    import pandas as pd

    activity_dir = Path(__file__).resolve().parents[1]
    data_dir = activity_dir / "data"
    submission_dir = activity_dir / "submission"

    for split in ["train", "test"]:
        split_dir = data_dir / split
        targets = sorted(
            path.name for path in split_dir.iterdir() if path.is_dir()
        )

        rows = []
        for target in targets:
            files = sorted(
                path for path in (split_dir / target).glob("*.txt")
            )
            for file in files:
                phrase = file.read_text(encoding="utf-8").strip()
                rows.append({"phrase": phrase, "target": target})

        dataframe = pd.DataFrame(rows, columns=["phrase", "target"])
        submission_dir.mkdir(parents=True, exist_ok=True)
        dataframe.to_csv(
            submission_dir / f"{split}_dataset.csv", index=False
        )
