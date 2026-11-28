"""Panama Load Forecasting — interactive results dashboard (Streamlit).

Reads the exported outputs of the Colab GPU run in results/ and lets you explore them.
Run locally:  streamlit run app.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
RES = ROOT / "results"
TAB = RES / "tables"
FIG = RES / "figures"
LOCKDOWN = pd.Timestamp("2020-03-15")
REPO_URL = "https://github.com/ydv-sahil/panama-load-forecasting-dl"
NOTEBOOK_URL = REPO_URL + "/blob/main/colab/Panama_STLF_Deep_Learning.ipynb"

st.set_page_config(page_title="Panama Load Forecasting", page_icon="⚡", layout="wide")

MODEL_ORDER = ["GRU", "LSTM", "CNN-LSTM", "TCN", "Transformer", "MLP", "DL ensemble",
               "Ridge", "XGBoost", "Pre-dispatch (CND)", "Seasonal naive (168h)", "Seasonal naive (24h)"]
COLORS = {
    "Actual": "#111827", "GRU": "#0ea5e9", "LSTM": "#2563eb", "CNN-LSTM": "#16a34a", "TCN": "#a3a300",
    "Transformer": "#dc2626", "MLP": "#9333ea", "DL ensemble": "#db2777", "Ridge": "#92400e",
    "XGBoost": "#ea580c", "Pre-dispatch (CND)": "#6b7280", "Seasonal naive (168h)": "#9ca3af",
    "Seasonal naive (24h)": "#cbd5e1",
}
FAMILY = {"deep": "Deep learning", "baseline": "Classical baseline", "ensemble": "Deep ensemble",
          "operator (week-ahead)": "Grid operator (CND)"}
FAMILY_COLORS = {"Deep learning": "#2563eb", "Deep ensemble": "#db2777",
                 "Classical baseline": "#ea580c", "Grid operator (CND)": "#6b7280"}
PERIODS = {"Full test year": "Test MAPE", "Before lockdown": "Pre-COVID MAPE", "During lockdown": "COVID MAPE"}


# --------------------------------------------------------------------------- data
@st.cache_data
def load():
    res = pd.read_csv(TAB / "table1_main_results.csv")
    res["Family"] = res["Type"].map(FAMILY).fillna(res["Type"])
    pred = pd.read_csv(RES / "test_day_ahead_predictions.csv", parse_dates=["datetime"]).set_index("datetime")
    abl = pd.read_csv(TAB / "table5_ablation.csv")
    conf = pd.read_csv(TAB / "table4_conformal.csv")
    dm = pd.read_csv(TAB / "table3_diebold_mariano.csv").rename(columns={"Unnamed: 0": "Model"})
    hol = pd.read_csv(TAB / "table2_holiday_mape.csv").rename(columns={"Unnamed: 0": "Model"})
    hist = json.loads((RES / "run_info.json").read_text())["histories"]
    return res, pred, abl, conf, dm, hol, hist


@st.cache_data
def ape(pred):
    """Absolute percentage error per hour and model."""
    models = [c for c in pred.columns if c != "Actual"]
    return pred[models].sub(pred["Actual"], axis=0).abs().div(pred["Actual"], axis=0) * 100


res, pred, abl, conf, dm, hol, hist = load()
APE = ape(pred)
models_available = [m for m in MODEL_ORDER if m in pred.columns]


def mape_of(model, mask=None):
    s = APE[model] if mask is None else APE.loc[mask, model]
    return float(s.mean())


# --------------------------------------------------------------------------- header
forecasters = res[~res["Type"].str.startswith("operator")]
best_full = forecasters.loc[forecasters["Test MAPE"].idxmin()]
best_pre = forecasters.loc[forecasters["Pre-COVID MAPE"].idxmin()]
operator = res[res["Type"].str.startswith("operator")].iloc[0]
classical = res[res["Type"] == "baseline"]
best_classical_pre = classical.loc[classical["Pre-COVID MAPE"].idxmin()]
deep = res[res["Type"] == "deep"]
ridge = res[res["Model"] == "Ridge"].iloc[0]
cut_op = 100 * (1 - best_pre["Pre-COVID MAPE"] / operator["Pre-COVID MAPE"])
cut_cl = 100 * (1 - best_pre["Pre-COVID MAPE"] / best_classical_pre["Pre-COVID MAPE"])

st.caption("ADL project · Panama national electricity demand · day-ahead forecasts, 24 hours")
st.title("Panama Load Forecasting")
st.markdown(
    f"Before the COVID-19 lockdown, **{best_pre['Model']}** was the most accurate model at "
    f"**{best_pre['Pre-COVID MAPE']:.2f}%** MAPE, **{cut_op:.0f}%** lower than the grid operator's own forecast. "
    f"Over the full test year **{best_full['Model']}** ranks first at **{best_full['Test MAPE']:.2f}%**, because the "
    f"deep models degrade to **{deep['COVID MAPE'].min():.2f}–{deep['COVID MAPE'].max():.2f}%** once the lockdown starts."
)
st.caption("Test year 1 Jul 2019 – 27 Jun 2020, one forecast issued at 00:00 for each of 362 days. "
           "Trained on 2015–2018, selected on H1 2019. Lockdown period from 15 Mar 2020.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Best model, full test year", f"{best_full['Test MAPE']:.2f}%", help="MAPE, Jul 2019 – Jun 2020")
c1.caption(best_full["Model"])
c2.metric("Best before the lockdown", f"{best_pre['Pre-COVID MAPE']:.2f}%",
          delta=f"-{cut_cl:.0f}% vs best classical model", delta_color="inverse")
c2.caption(best_pre["Model"])
c3.metric("Operator forecast, before lockdown", f"{operator['Pre-COVID MAPE']:.2f}%",
          delta=f"-{cut_op:.0f}% with {best_pre['Model']}", delta_color="inverse")
c3.caption("CND week-ahead pre-dispatch")
c4.metric("Deep models during lockdown", f"{deep['COVID MAPE'].min():.2f}–{deep['COVID MAPE'].max():.2f}%")
c4.caption(f"Ridge holds at {ridge['COVID MAPE']:.2f}% · 15 Mar – 27 Jun 2020")

tabs = st.tabs(["Model comparison", "Forecast explorer", "Error patterns", "Inside the models",
                "Uncertainty & significance", "Report figures", "About"])

# --------------------------------------------------------------------------- 1 comparison
with tabs[0]:
    period = st.radio("Test period", list(PERIODS), horizontal=True, key="period")
    col = PERIODS[period]
    d = res.sort_values(col)
    fig = px.bar(d, x=col, y="Model", orientation="h", color="Family", color_discrete_map=FAMILY_COLORS,
                 category_orders={"Model": d["Model"].tolist()}, text=d[col].map(lambda v: f"{v:.2f}%"),
                 hover_data={"Test MAPE": ":.2f", "Pre-COVID MAPE": ":.2f", "COVID MAPE": ":.2f", "Test MAE": ":.1f", col: False})
    fig.update_layout(height=470, yaxis=dict(autorange="reversed", title=None), xaxis_title="MAPE (%) — lower is better",
                      legend_title=None, legend=dict(orientation="h", y=1.08), margin=dict(l=10, r=30, t=30, b=10))
    fig.update_traces(textposition="outside", cliponaxis=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("All results")
    st.caption("Deep models are averaged over 3 seeds; seed std is the spread of test MAPE across seeds. Click a column to sort.")
    table = res[["Model", "Family", "Test MAPE", "Pre-COVID MAPE", "COVID MAPE", "Test MAE", "Test RMSE", "Test R2",
                 "Val MAPE", "MAPE seed std", "Params", "Train time/run (s)"]].rename(columns={
        "Pre-COVID MAPE": "Before lockdown", "COVID MAPE": "During lockdown", "Test MAE": "MAE (MW)",
        "Test RMSE": "RMSE (MW)", "Test R2": "R²", "MAPE seed std": "Seed std", "Train time/run (s)": "Train s/run"})
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "Test MAPE": st.column_config.NumberColumn(format="%.2f"),
        "Before lockdown": st.column_config.NumberColumn(format="%.2f"),
        "During lockdown": st.column_config.NumberColumn(format="%.2f"),
        "MAE (MW)": st.column_config.NumberColumn(format="%.1f"),
        "RMSE (MW)": st.column_config.NumberColumn(format="%.1f"),
        "R²": st.column_config.NumberColumn(format="%.3f"),
        "Val MAPE": st.column_config.NumberColumn(format="%.2f"),
        "Seed std": st.column_config.NumberColumn(format="%.3f"),
        "Params": st.column_config.NumberColumn(format="%d"),
        "Train s/run": st.column_config.NumberColumn(format="%.1f"),
    })

# --------------------------------------------------------------------------- 2 explorer
with tabs[1]:
    mondays = [d for d in pred.index.normalize().unique() if d.day_of_week == 0]
    presets = {"Lockdown begins · 16 Mar 2020": "2020-03-16", "Full lockdown · 13 Apr 2020": "2020-04-13",
               "National holidays · 4 Nov 2019": "2019-11-04", "Normal week · 13 Jan 2020": "2020-01-13",
               "Pick any week": None}
    a, b = st.columns([1, 2])
    choice = a.selectbox("Week", list(presets), key="preset")
    if presets[choice]:
        week = pd.Timestamp(presets[choice])
    else:
        week = a.selectbox("Week starting", mondays, index=mondays.index(pd.Timestamp("2020-03-16")),
                           format_func=lambda d: d.strftime("%a %d %b %Y"), key="week")
    chosen = b.multiselect("Models", models_available, default=["GRU", "Ridge", "Pre-dispatch (CND)"], key="models")
    w = pred.loc[week: week + pd.Timedelta(days=7) - pd.Timedelta(hours=1)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=w.index, y=w["Actual"], name="Actual demand", line=dict(color=COLORS["Actual"], width=3)))
    for m in chosen:
        fig.add_trace(go.Scatter(x=w.index, y=w[m], name=m, line=dict(color=COLORS.get(m), width=1.8)))
    fig.update_layout(height=430, hovermode="x unified", yaxis_title="National demand (MW)", legend=dict(orientation="h", y=1.1),
                      margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")
    if chosen:
        wm = pd.DataFrame({"Model": chosen, "MAPE this week (%)": [mape_of(m, w.index) for m in chosen]}).sort_values("MAPE this week (%)")
        st.dataframe(wm, hide_index=True, column_config={"MAPE this week (%)": st.column_config.NumberColumn(format="%.2f")})

# --------------------------------------------------------------------------- 3 error patterns
with tabs[2]:
    sel = st.multiselect("Models", models_available, default=["GRU", "CNN-LSTM", "TCN", "Ridge", "XGBoost", "Pre-dispatch (CND)"],
                         key="pattern_models")
    l, r = st.columns(2)
    monthly = APE[sel].resample("MS").mean().reset_index().melt("datetime", var_name="Model", value_name="MAPE (%)")
    fig = px.line(monthly, x="datetime", y="MAPE (%)", color="Model", markers=True, color_discrete_map=COLORS)
    fig.add_vline(x=LOCKDOWN, line_dash="dash", line_color="#9ca3af")
    fig.add_annotation(x=LOCKDOWN, y=1, yref="paper", text="Lockdown", showarrow=False, xanchor="left")
    fig.update_layout(title="Error month by month", height=400, xaxis_title=None, legend_title=None, margin=dict(l=10, r=10, t=50, b=10))
    l.plotly_chart(fig, width="stretch")
    hourly = APE[sel].groupby(APE.index.hour).mean().reset_index(names="Hour").melt("Hour", var_name="Model", value_name="MAPE (%)")
    fig = px.line(hourly, x="Hour", y="MAPE (%)", color="Model", markers=True, color_discrete_map=COLORS)
    fig.update_layout(title="Error by hour of day", height=400, legend_title=None, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis=dict(tickmode="array", tickvals=list(range(0, 24, 3)), ticktext=[f"{h:02d}:00" for h in range(0, 24, 3)]))
    r.plotly_chart(fig, width="stretch")
    st.info("Deep-model errors concentrate in office hours (08:00–17:00) after March 2020: the lockdown removed commercial "
            "daytime load, while the networks kept predicting the normal weekday peak from calendar features.")
    st.subheader("Holidays vs other days")
    st.dataframe(hol.rename(columns={"holidays": "Holidays MAPE (%)", "non-holidays": "Other days MAPE (%)"}), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["Holidays MAPE (%)", "Other days MAPE (%)"]})

# --------------------------------------------------------------------------- 4 inside the models
with tabs[3]:
    l, r = st.columns(2)
    a2 = abl.copy()
    a2["Variant"] = a2["Variant"].replace({a2["Variant"].iloc[0]: "Full model"})
    delta_col = [c for c in a2.columns if c.startswith("Δ")][0]
    a2["label"] = [f"{m:.2f}%" if i == 0 else f"{m:.2f}% ({d:+.2f})" for i, (m, d) in enumerate(zip(a2["MAPE"], a2[delta_col]))]
    fig = px.bar(a2, x="MAPE", y="Variant", orientation="h", text="label",
                 color=["Full model"] + ["Variant"] * (len(a2) - 1), color_discrete_map={"Full model": "#6b7280", "Variant": "#16a34a"})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(title="What the CNN-LSTM relies on (ablation)", height=380, showlegend=False,
                      yaxis=dict(autorange="reversed", title=None), xaxis_title="Test MAPE (%)", margin=dict(l=10, r=60, t=50, b=10))
    l.plotly_chart(fig, width="stretch")
    l.caption("Retrained with seed 0 without each input group. Calendar features matter most; weather adds almost nothing.")
    rows = [{"Model": m, "Epoch": i + 1, "Validation loss": v} for m, h in hist.items() for i, v in enumerate(h["val"])]
    fig = px.line(pd.DataFrame(rows), x="Epoch", y="Validation loss", color="Model", log_y=True, color_discrete_map=COLORS)
    fig.update_layout(title="Training curves (seed 0)", height=380, legend_title=None, margin=dict(l=10, r=10, t=50, b=10))
    r.plotly_chart(fig, width="stretch")
    r.caption("Validation loss (standardised MSE, log scale). Early stopping restores the best epoch.")

# --------------------------------------------------------------------------- 5 uncertainty & significance
with tabs[4]:
    st.subheader("Prediction intervals")
    st.caption("Split-conformal intervals around the CNN-LSTM, calibrated on H1 2019. Coverage collapses once the "
               "lockdown breaks the calibration (exchangeability no longer holds).")
    cf = conf.rename(columns={"nominal coverage": "Target", "mean width (MW)": "Mean width (MW)", "coverage Test (full)": "Full year",
                              "coverage Pre-COVID": "Before lockdown", "coverage COVID": "During lockdown"})
    long = cf.melt(id_vars=["Target"], value_vars=["Full year", "Before lockdown", "During lockdown"], var_name="Period", value_name="Coverage")
    long["Target"] = long["Target"].map(lambda v: f"{v:.0%} target")
    fig = px.bar(long, x="Target", y="Coverage", color="Period", barmode="group", text=long["Coverage"].map(lambda v: f"{v:.0%}"),
                 color_discrete_map={"Full year": "#2563eb", "Before lockdown": "#16a34a", "During lockdown": "#dc2626"})
    for t in conf["nominal coverage"]:
        fig.add_hline(y=t, line_dash="dot", line_color="#9ca3af")
    fig.update_layout(height=380, yaxis_tickformat=".0%", xaxis_title=None, legend_title=None, margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch")
    st.subheader("Are the differences real?")
    st.caption("Diebold–Mariano tests on absolute error, each model against the CNN-LSTM (HLN correction, 23 lags). "
               "A negative statistic means the model is more accurate than the CNN-LSTM.")
    st.dataframe(dm.sort_values("DM statistic"), hide_index=True, width="stretch",
                 column_config={"DM statistic": st.column_config.NumberColumn(format="%.2f"),
                                "p-value": st.column_config.NumberColumn(format="%.2e")})

# --------------------------------------------------------------------------- 6 figures
with tabs[5]:
    st.caption("Figures exported by the Colab notebook.")
    figs = sorted(FIG.glob("*.png"))
    for i in range(0, len(figs), 2):
        cols = st.columns(2)
        for c, f in zip(cols, figs[i:i + 2]):
            c.image(str(f), caption=f.stem.replace("_", " "), width="stretch")

# --------------------------------------------------------------------------- 7 about
with tabs[6]:
    st.markdown(f"""
**Data.** 48,048 hourly records of Panama's national electricity demand (Jan 2015 – Jun 2020) from the
[Kaggle dataset](https://www.kaggle.com/datasets/ernestojaguilar/shortterm-electricity-load-forecasting-panama),
with MERRA-2 weather for Tocumen, Santiago and David plus holiday and school flags. 16 blackout hours were interpolated.

**Task.** From the last 168 hours of load, weather and calendar data plus the known covariates of the next day,
predict the next 24 hourly loads in one shot (direct multi-horizon).

**Split.** Train 2015–2018, validation Jan–Jun 2019 (early stopping and model selection), test Jul 2019 – Jun 2020.

**Models.** MLP, sequence-to-sequence LSTM and GRU, CNN-LSTM, TCN, Transformer encoder (3 seeds each, T4 GPU),
against seasonal naive, Ridge, XGBoost and the operator's week-ahead pre-dispatch forecast.

**MAPE** is the mean of |forecast − actual| / actual over every forecast hour. MAE and RMSE are in MW.

**Caveat.** Future weather uses reanalysis values, i.e. a perfect weather forecast; the ablation shows weather adds little.

Code and full report: [GitHub repository]({REPO_URL}) · [Colab notebook]({NOTEBOOK_URL})
""")
