"""Dashboard supply chain : KPIs, prévisions, politique et simulateur."""

import json
import sys
from pathlib import Path
from statistics import NormalDist

import plotly.express as px
import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import inventory as inv  # noqa: E402
from src import reporting as r  # noqa: E402

REPORTS = ROOT / "reports"
st.set_page_config(page_title="Supply Chain Analytics", layout="wide")


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


@st.cache_data
def load_table(name: str) -> pl.DataFrame:
    return pl.read_parquet(REPORTS / name)


@st.cache_data
def simulate(z, order_cost, holding_rate, shortage_mult, lead, review_days, cover):
    items = r.to_items(load_table("simulator_inputs.parquet"), shortage_mult)
    return inv.run_policies(
        items, z=z, review_days=review_days, order_cost=order_cost,
        holding_rate=holding_rate, reference_cover=cover, lead_override=lead,
    )


p2, p4 = load_json("metrics_phase2.json"), load_json("metrics_phase4.json")
benchmark = load_table("forecast_benchmark.parquet")
preds = load_table("forecast_predictions.parquet")
segments = load_table("abc_xyz_train.parquet")

st.title("Supply Chain Analytics")
st.caption("Données DataCo, stocks simulés, montants lus en euros (hypothèse 1:1).")
tab_kpi, tab_fc, tab_pol, tab_field = st.tabs(
    ["KPIs & ABC/XYZ", "Prévisions", "Politique & Simulateur", "Validation terrain"])

with tab_kpi:
    g = p2["global"]
    c1, c2, c3 = st.columns(3)
    c1.metric("OTIF (proxy)", f"{g['otif']:.1%}")
    c2.metric("Taux de retard", f"{g['taux_retard']:.1%}")
    c3.metric("Taux de marge", f"{g['taux_marge']:.1%}")

    modes = pl.DataFrame(p2["by_dimension"]["Shipping Mode"])
    fig = px.bar(x=modes["Shipping Mode"].to_list(), y=modes["taux_retard"].to_list(),
                 labels={"x": "Mode", "y": "Taux de retard"}, title="Retards par mode")
    fig.update_yaxes(tickformat=".0%", rangemode="tozero")
    st.plotly_chart(fig)

    cells = {x["segment"]: x for x in p2["segments"]}
    share = [[cells.get(a + x, {}).get("part_ca", 0.0) for x in "XYZ"] for a in "ABC"]
    text = [[f"{a + x} : {cells.get(a + x, {}).get('n_sku', 0)} SKU" for x in "XYZ"]
            for a in "ABC"]
    heat = px.imshow(share, x=list("XYZ"), y=list("ABC"), color_continuous_scale="Blues",
                     title="Matrice ABC/XYZ (couleur : part du CA)")
    heat.update_traces(text=text, texttemplate="%{text}")
    st.plotly_chart(heat)

with tab_fc:
    level = st.radio("Vue", ["segment", "category", "unique_id"], horizontal=True,
                     format_func={"segment": "Segment", "category": "Catégorie",
                                  "unique_id": "Produit"}.get)
    choice = st.selectbox("Sélection", preds[level].unique().sort().to_list())
    models = st.multiselect(
        "Modèles", ["Selection", "SeasonalNaive", "AutoETS", "AutoARIMA", "LightGBM"],
        default=["Selection", "SeasonalNaive", "LightGBM"])
    series = (preds.filter(pl.col(level) == choice).group_by("ds")
              .agg(pl.col("y", *models).sum()).sort("ds"))
    long = series.rename({"y": "Réel"}).unpivot(
        index="ds", variable_name="série", value_name="quantité")
    st.plotly_chart(px.line(long.to_pandas(), x="ds", y="quantité", color="série",
                            title="Réel et prévisions backtestées (validation puis test)"))
    st.subheader("WAPE / MAE sur le test")
    for name, key in [("Par segment", "segment"), ("Par catégorie", "categorie")]:
        st.markdown(f"**{name}**")
        st.dataframe(benchmark.filter(
            (pl.col("split") == "test") & (pl.col("niveau") == key)
        ).select("groupe", "model", "wape", "mae", "biais").sort("groupe", "wape"))

with tab_pol:
    params = p4["params"]
    c1, c2 = st.columns(2)
    z = c1.slider("z (niveau de service)", 0.0, 3.0, float(params["z"]), 0.005,
                  format="%.3f", key="z")
    c1.caption(f"Service par cycle théorique : {NormalDist().cdf(z):.1%}")
    observed = c1.checkbox("Utiliser les délais observés (expédition client)", True, key="obs")
    lead = c1.slider("Délai d'approvisionnement (jours)", 1, 45, 7, disabled=observed, key="lead")
    order_cost = c2.slider("Coût par commande S (€)", 1.0, 500.0, float(params["order_cost"]))
    holding = c2.slider("Taux de possession annuel (H = taux × coût unitaire)", 0.05, 0.60,
                        float(params["holding_rate"]), 0.01)
    shortage = c2.slider("Coût de rupture (multiple de la marge unitaire)", 0.5, 5.0, 1.0, 0.5)
    st.caption("Le coût de rupture change l'impact financier, pas SS, ROP ni EOQ "
               "(le service est fixé par z).")

    results = simulate(z, order_cost, holding, shortage, None if observed else lead,
                       params["review_days"], params["reference_cover"])
    results = results.join(segments.select("unique_id", "segment", "category"), on="unique_id")
    pick_seg = st.multiselect("Segments", results["segment"].unique().sort().to_list())
    pick_cat = st.multiselect("Catégories", results["category"].unique().sort().to_list())
    if pick_seg:
        results = results.filter(pl.col("segment").is_in(pick_seg))
    if pick_cat:
        results = results.filter(pl.col("category").is_in(pick_cat))

    if results.is_empty():
        st.info("Aucun produit pour ces filtres.")
    else:
        ref, opt = inv.summarize(results, "ref"), inv.summarize(results, "opt")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Coût annuel optimisé", f"{opt['cout_total']:,.0f} €")
        c2.metric("Gain vs référence", f"{ref['cout_total'] - opt['cout_total']:,.0f} €")
        c3.metric("Fill rate", f"{opt['fill_rate']:.1%}")
        c4.metric("Jours-SKU en rupture", f"{opt['taux_rupture']:.1%}")
        keys = ["cout_stockage", "cout_commande", "cout_rupture"]
        costs = pl.DataFrame([{"politique": name, "poste": k, "€/an": values[k]}
                              for name, values in [("Référence", ref), ("Optimisée", opt)]
                              for k in keys])
        st.plotly_chart(px.bar(costs.to_pandas(), x="poste", y="€/an", color="politique",
                               barmode="group"))
        table = results.select("unique_id", "category", "segment", "ss", "rop", "eoq",
                               "gain_annuel").sort("gain_annuel", descending=True)
        st.dataframe(table)
        st.download_button("Télécharger (CSV)", table.write_csv(), "politique.csv", "text/csv")

with tab_field:
    st.markdown("Données à collecter avant d'appliquer la politique en conditions réelles.")
    st.dataframe(r.checklist_frame())
