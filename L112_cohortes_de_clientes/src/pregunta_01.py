import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def build_cohort_analysis() -> pd.DataFrame:
    """
    Una tienda quiere saber si sus clientes vuelven a comprar después de su
    primera compra. Para responder, agrupe a los clientes en cohortes según
    el mes de su primera compra y mida, mes a mes, qué proporción de cada
    cohorte vuelve a comprar. Use `data/sales.csv.gz`, que tiene una fila por
    orden con su cliente (`CustomerID`) y su fecha (`OrderDate`).

    Use estas definiciones:

    - `cohort_month`: el mes de la primera compra del cliente, escrito como
      `AAAA-MM`.
    - `period_index`: los meses transcurridos desde `cohort_month`; es 0 en el
      mes de la primera compra, 1 en el mes siguiente, y así sucesivamente.
    - `active_customers`: la cantidad de clientes distintos de la cohorte que
      compraron en ese período.
    - `cohort_size`: la cantidad de clientes de la cohorte, es decir, sus
      clientes activos en el período 0.
    - `retention_rate`: `active_customers` sobre `cohort_size`.

    Genere dos archivos en `submission/`:

    1. `cohort_retention.csv`, sin el índice de Pandas, con las columnas
       `cohort_month`, `period_index`, `active_customers`, `cohort_size` y
       `retention_rate`, y una fila por cada combinación cohorte–período
       observada, ordenadas por cohorte y período.

    2. `cohort_retention_heatmap.png`, un mapa de calor de `retention_rate`
       con una fila por cohorte (eje vertical) y una columna por período
       (eje horizontal). Muestre los valores como porcentajes. Los períodos
       que todavía no se pueden observar para una cohorte no significan
       retención cero: déjelos vacíos en el mapa.

    La función también debe retornar la tabla de retención.

    Ejemplo del formato de `cohort_retention.csv`:

        cohort_month,period_index,active_customers,cohort_size,retention_rate
        2022-01,0,100,100,1.0
        2022-01,1,26,100,0.26
        ...
    """

    df = pd.read_csv("data/sales.csv.gz", parse_dates=["OrderDate"])
    df["order_month"] = df["OrderDate"].dt.to_period("M")

    cohort_month = (
        df.groupby("CustomerID")["order_month"]
        .min()
        .rename("cohort_month")
    )
    df = df.join(cohort_month, on="CustomerID")
    df["period_index"] = (
        df["order_month"].astype("int64") - df["cohort_month"].astype("int64")
    )

    retention = (
        df.groupby(["cohort_month", "period_index"])["CustomerID"]
        .nunique()
        .rename("active_customers")
        .reset_index()
    )
    cohort_size = (
        retention[retention["period_index"] == 0]
        .set_index("cohort_month")["active_customers"]
    )
    retention["cohort_size"] = retention["cohort_month"].map(cohort_size)
    retention["retention_rate"] = (
        retention["active_customers"] / retention["cohort_size"]
    )
    retention = retention.sort_values(
        ["cohort_month", "period_index"]
    ).reset_index(drop=True)

    retention_out = retention.copy()
    retention_out["cohort_month"] = retention_out["cohort_month"].astype(str)
    retention_out = retention_out[
        [
            "cohort_month",
            "period_index",
            "active_customers",
            "cohort_size",
            "retention_rate",
        ]
    ]
    retention_out.to_csv("submission/cohort_retention.csv", index=False)

    pivot = retention_out.pivot(
        index="cohort_month", columns="period_index", values="retention_rate"
    )
    annotations = pivot.map(
        lambda value: "" if pd.isna(value) else f"{value:.0%}"
    )

    plt.figure(figsize=(12, 6))
    sns.heatmap(
        pivot,
        annot=annotations,
        fmt="",
        cmap="YlGnBu",
        cbar_kws={"label": "Retención"},
    )
    plt.title("Retención de cohortes de clientes")
    plt.xlabel("Período (meses desde la primera compra)")
    plt.ylabel("Cohorte (mes de la primera compra)")
    plt.tight_layout()
    plt.savefig("submission/cohort_retention_heatmap.png", dpi=150)
    plt.close()

    return retention_out
