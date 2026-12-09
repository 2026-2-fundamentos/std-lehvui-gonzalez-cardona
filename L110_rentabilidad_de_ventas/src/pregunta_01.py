import pandas as pd


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Una cadena de suministros de oficina vende mucho, pero la gerencia
    sospecha que parte de esas ventas no deja utilidad. El archivo
    `data/superstore_orders.csv.gz` tiene una fila por línea de pedido, con
    el número de pedido (`Order ID`), las ventas (`Sales`), la utilidad
    (`Profit`), el descuento aplicado (`Discount`, como proporción), el
    segmento del cliente (`Customer Segment`) y la categoría del producto
    (`Product Category`). Una utilidad negativa significa que la línea se
    vendió con pérdida.

    Use estas definiciones:

    - Margen (`profit_margin`): utilidad sobre ventas.
    - Línea con pérdida: una línea cuya utilidad es negativa.
    - `loss_line_rate`: la proporción de líneas con pérdida.
    - `lost_profit`: la suma de las pérdidas de las líneas con pérdida,
      escrita como número positivo.
    - Rango de descuento (`discount_band`): `0%` si no hubo descuento,
      `1%-5%` si fue mayor que 0 y hasta 5 %, `6%-10%` si fue mayor que 5 % y
      hasta 10 %, y `más de 10%` en otro caso.

    Genere tres archivos en `submission/`, sin el índice de Pandas y con las
    columnas en el orden indicado:

    1. `profitability_summary.csv`, con una sola fila: `lines` (cantidad de
       líneas), `orders` (pedidos distintos), `sales`, `profit`,
       `profit_margin`, `loss_lines` (cantidad de líneas con pérdida),
       `loss_line_rate` y `lost_profit`.

    2. `discount_summary.csv`, con una fila por rango de descuento, en el
       orden en que se definieron arriba: `discount_band`, `lines`, `sales`,
       `profit`, `profit_margin`, `loss_line_rate` y `lost_profit`.

    3. `priority_segments.csv`, con los cinco segmentos segmento–categoría
       que más utilidad pierden: `Customer Segment`, `Product Category`,
       `lines`, `sales`, `profit`, `profit_margin` y `lost_profit`. Considere
       solamente segmentos con al menos 100 líneas y ordénelos por
       `lost_profit` de mayor a menor.

    La función también debe retornar las tres tablas, en el mismo orden.

    Ejemplo del formato de `discount_summary.csv`:

        discount_band,lines,sales,profit,profit_margin,loss_line_rate,...
        0%,166,170539.05,29472.3789,0.1728,0.488,...
        ...
    """

    df = pd.read_csv(
        "data/superstore_orders.csv.gz",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
    )

    profit = df["Profit"]
    sales = df["Sales"]
    loss_mask = profit < 0

    profitability_summary = pd.DataFrame(
        [
            {
                "lines": len(df),
                "orders": df["Order ID"].nunique(),
                "sales": sales.sum(),
                "profit": profit.sum(),
                "profit_margin": profit.sum() / sales.sum(),
                "loss_lines": int(loss_mask.sum()),
                "loss_line_rate": loss_mask.mean(),
                "lost_profit": -profit[loss_mask].sum(),
            }
        ]
    )

    discount = df["Discount"]
    band = pd.Series("más de 10%", index=df.index)
    band[discount <= 0] = "0%"
    band[(discount > 0) & (discount <= 0.05)] = "1%-5%"
    band[(discount > 0.05) & (discount <= 0.10)] = "6%-10%"
    df = df.assign(discount_band=band)

    def _discount_row(g):
        loss = g["Profit"] < 0
        return pd.Series(
            {
                "lines": len(g),
                "sales": g["Sales"].sum(),
                "profit": g["Profit"].sum(),
                "profit_margin": g["Profit"].sum() / g["Sales"].sum(),
                "loss_line_rate": loss.mean(),
                "lost_profit": -g.loc[loss, "Profit"].sum(),
            }
        )

    band_order = ["0%", "1%-5%", "6%-10%", "más de 10%"]
    discount_summary = (
        df.groupby("discount_band")
        .apply(_discount_row, include_groups=False)
        .reindex(band_order)
        .rename_axis("discount_band")
        .reset_index()
    )

    def _segment_row(g):
        loss = g["Profit"] < 0
        return pd.Series(
            {
                "lines": len(g),
                "sales": g["Sales"].sum(),
                "profit": g["Profit"].sum(),
                "profit_margin": g["Profit"].sum() / g["Sales"].sum(),
                "lost_profit": -g.loc[loss, "Profit"].sum(),
            }
        )

    segments = (
        df.groupby(["Customer Segment", "Product Category"])
        .apply(_segment_row, include_groups=False)
        .reset_index()
    )
    priority_segments = (
        segments[segments["lines"] >= 100]
        .sort_values("lost_profit", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    profitability_summary = profitability_summary[
        [
            "lines",
            "orders",
            "sales",
            "profit",
            "profit_margin",
            "loss_lines",
            "loss_line_rate",
            "lost_profit",
        ]
    ].round(4)
    discount_summary = discount_summary[
        [
            "discount_band",
            "lines",
            "sales",
            "profit",
            "profit_margin",
            "loss_line_rate",
            "lost_profit",
        ]
    ].round(4)
    priority_segments = priority_segments[
        [
            "Customer Segment",
            "Product Category",
            "lines",
            "sales",
            "profit",
            "profit_margin",
            "lost_profit",
        ]
    ].round(4)

    profitability_summary.to_csv(
        "submission/profitability_summary.csv", index=False
    )
    discount_summary.to_csv("submission/discount_summary.csv", index=False)
    priority_segments.to_csv("submission/priority_segments.csv", index=False)

    return profitability_summary, discount_summary, priority_segments
