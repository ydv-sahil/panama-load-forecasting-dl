"""Generates colab/Panama_STLF_Deep_Learning.ipynb (self-contained Google Colab notebook).

    python tools/build_colab_notebook.py
"""
from pathlib import Path

import nbformat as nbf

C = []  # cells


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip("\n")))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip("\n")))


# =========================================================================== #
md(r"""
# Short-Term Electricity Load Forecasting for Panama with Deep Learning
### A comparative study of recurrent, convolutional and attention-based architectures for day-ahead demand forecasting

**Course:** Advanced Deep Learning (ADL) &nbsp;·&nbsp; **Dataset:** [Short-term electricity load forecasting (Panama) — Kaggle](https://www.kaggle.com/datasets/ernestojaguilar/shortterm-electricity-load-forecasting-panama)

---

**Abstract.** Day-ahead forecasts of electricity demand are central to unit commitment, economic dispatch and market operation. We use 5.5 years of hourly national demand for Panama (January 2015 – June 2020), together with weather reanalysis for three cities and calendar information. We treat day-ahead forecasting as a *direct multi-horizon regression* problem: the previous 168 hours plus the known covariates of the next 24 hours are mapped to the 24 hourly loads of the next day. We compare six deep architectures (a multilayer perceptron, sequence-to-sequence LSTM and GRU, a CNN-LSTM hybrid, a Temporal Convolutional Network and a Transformer encoder) against seasonal-naive, ridge-regression and gradient-boosted-tree baselines, and against the official week-ahead pre-dispatch forecast of Panama's grid operator (CND). Models are trained on 2015–2018, selected on January–June 2019 and tested out-of-sample on July 2019 – June 2020. The test year includes the abrupt structural break caused by the COVID-19 lockdown. Every deep model is trained with three random seeds, and we report mean ± standard deviation. We assess differences with the Diebold–Mariano test, measure the contribution of each input group and of the lookback length by ablation, and attach distribution-free prediction intervals using split conformal prediction.

**Results (reference run, T4 GPU).** Before the lockdown, the recurrent sequence-to-sequence models and the deep ensemble reach **2.8–2.9% MAPE**. That is about 18% lower than the best classical model (Ridge, 3.45%) and about 44% lower than the operator's forecast (5.06%). During the lockdown the same models degrade to 8–12% MAPE, while a ridge model on lagged load stays at 5.6%. Over the full test year, Ridge therefore ranks first (4.06%), followed by XGBoost (4.46%) and the TCN (4.60%). Ablation shows that the networks rely mainly on calendar inputs (+1.0 MAPE points when removed) and hardly on weather. The 90% conformal intervals cover 83% of hours before the lockdown and only 36% during it. Deep models are the most accurate forecasters under stable conditions, but they need drift monitoring and re-training to survive structural breaks.

---

**How to run (Google Colab):** `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`.
The dataset is downloaded automatically from Kaggle. If the download fails, you will be asked to upload the two CSV files.
A full run (9 models × 3 seeds + ablations) takes roughly **45–75 minutes on a T4 GPU**. All figures, tables (CSV + LaTeX) and model checkpoints are written to `outputs/` and offered as a zip download at the end.

**Contents**
1. Introduction & related work
2. Environment & configuration
3. Data acquisition and cleaning
4. Exploratory data analysis
5. Problem formulation & feature engineering
6. Models
7. Training protocol
8. Experiments
9. Results
10. Statistical significance (Diebold–Mariano)
11. Uncertainty quantification (split conformal prediction)
12. Ablation study
13. Discussion, limitations & conclusion
14. References
""")

md(r"""
## 1. Introduction & related work

Electricity cannot be stored cheaply at grid scale, so generation must match demand in real time. System operators therefore schedule generating units a day or a week ahead, based on load forecasts. Forecast errors translate directly into reserve costs, and in the worst case into reliability problems. Short-term load forecasting (STLF, horizons of hours to a week) has a long history, with statistical models (ARIMA, exponential smoothing, regression on weather and calendar effects) and, more recently, machine learning [Hong & Fan, 2016].

For this dataset specifically, **Aguilar Madrid & Antonio (2021)** compared tree-based ensembles (XGBoost, random forest, gradient boosting) and found that XGBoost outperformed the operator's weekly pre-dispatch forecast on 14 test weeks. Deep learning offers architectures with different *inductive biases* for sequences:

* **Recurrent networks**: LSTM [Hochreiter & Schmidhuber, 1997] and GRU [Cho et al., 2014] keep a hidden state that is updated hour by hour. *Encoder–decoder* (seq2seq) variants [Sutskever et al., 2014] read a history and then unroll over the forecast horizon.
* **Convolutional networks**: Temporal Convolutional Networks [Bai et al., 2018] use dilated causal convolutions to reach long receptive fields in parallel, and are often competitive with RNNs.
* **Attention**: the Transformer [Vaswani et al., 2017] lets every forecast hour attend directly to any past hour, for example the same hour one week earlier. Time-series variants such as the Temporal Fusion Transformer [Lim et al., 2021] build on this idea. Zeng et al. (2023), however, showed that simple linear models are strong competitors, so careful baselines are essential.

**Research questions.**
* **RQ1.** Do deep sequence models improve on strong classical baselines (seasonal naive, ridge, gradient boosting) and on the official pre-dispatch forecast for day-ahead load in Panama?
* **RQ2.** Which inductive bias (feed-forward, recurrent, convolutional, attention) works best, and are the differences statistically significant?
* **RQ3.** How much do weather inputs, calendar inputs and the lookback length contribute?
* **RQ4.** How robust are the models, and their uncertainty estimates, to the COVID-19 structural break?
""")

# =========================================================================== #
md("## 2. Environment & configuration")
code(r"""
import os, sys, glob, json, math, time, copy, random, shutil, subprocess, warnings
from pathlib import Path

IN_COLAB = "google.colab" in sys.modules
try:
    import kagglehub  # noqa: F401
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub"], check=False)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.linear_model import Ridge
from IPython.display import display, Markdown

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_XGB = False

warnings.filterwarnings("ignore")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True
NOTEBOOK_START = time.time()

print(f"Python {sys.version.split()[0]} | PyTorch {torch.__version__} | pandas {pd.__version__} | "
      f"XGBoost {'yes' if HAS_XGB else 'no (sklearn HGB fallback)'}")
print("Device:", DEVICE, f"({torch.cuda.get_device_name(0)})" if DEVICE.type == "cuda" else "")
if DEVICE.type != "cuda":
    print("WARNING: no GPU detected. In Colab use Runtime > Change runtime type > T4 GPU; "
          "a full run on CPU takes several hours.")
""")

code(r"""
# ---------------- experiment configuration ----------------
SMOKE = os.environ.get("PANAMA_SMOKE") == "1"   # tiny sanity-check run; keep False for the real experiment

CFG = dict(
    lookback=168,                     # hours of history given to the model (1 week)
    horizon=24,                       # hours predicted (day-ahead)
    train_end="2018-12-31 23:00",     # train: 2015-01-03 .. 2018-12-31
    val_end="2019-06-30 23:00",       # validation: 2019-01-01 .. 2019-06-30 (model selection, early stopping)
    covid_start="2020-03-15 00:00",   # test:  2019-07-01 .. 2020-06-27 ; COVID sub-period from mid-March 2020
    batch_size=256, lr=1e-3, weight_decay=1e-5,
    max_epochs=60, patience=8, lr_patience=3, lr_factor=0.5, grad_clip=1.0,
    seeds=[0, 1, 2],                  # every deep model is trained 3 times
    train_stride=1,                   # use every hourly forecast origin (full dataset)
    ablation_seed=0,
    gbm_rounds=3000,
)
if SMOKE:
    CFG.update(max_epochs=1, seeds=[0], train_stride=24, gbm_rounds=30)
SAVE_TO_DRIVE = False   # set True in Colab to also copy outputs/ to Google Drive (protects against disconnects)

H, L = CFG["horizon"], CFG["lookback"]
OUT = Path("outputs"); FIG = OUT / "figures"; TAB = OUT / "tables"; CKPT = OUT / "checkpoints"
for d in (FIG, TAB, CKPT):
    d.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 160, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
COLORS = {
    "Actual": "#111111", "Seasonal naive (24h)": "#c7c7c7", "Seasonal naive (168h)": "#969696",
    "Ridge": "#8c6d31", "XGBoost": "#e6550d", "GBM": "#e6550d", "MLP": "#9467bd", "LSTM": "#1f77b4",
    "GRU": "#17becf", "CNN-LSTM": "#2ca02c", "TCN": "#bcbd22", "Transformer": "#d62728",
    "DL ensemble": "#e377c2", "Pre-dispatch (CND)": "#7f7f7f",
}

def finish(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.show()

def save_table(df_, name, floatfmt="%.3f"):
    df_.to_csv(TAB / f"{name}.csv")
    try:
        df_.to_latex(TAB / f"{name}.tex", float_format=floatfmt, escape=True)
    except Exception as e:  # jinja2 missing etc.
        print("LaTeX export skipped:", e)

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

print(json.dumps(CFG, indent=1))
""")

# =========================================================================== #
md(r"""
## 3. Data acquisition and cleaning

The dataset (Aguilar Madrid, 2021) contains **hourly national electricity demand** (`nat_demand`, MW) from Panama's National Dispatch Centre (CND). Weather variables come from NASA's **MERRA-2** reanalysis for three cities: *Tocumen* (Panama City), *Santiago* and *David*. There are also holiday and school-period indicators. A second file contains the **weekly pre-dispatch load forecast** published by CND, which we use as the industry benchmark.

| column | description |
|---|---|
| `nat_demand` | national electricity load (MW), **target** |
| `T2M_*` | temperature at 2 m (°C) |
| `QV2M_*` | specific humidity at 2 m (kg/kg) |
| `TQL_*` | total precipitable liquid water (l/m²) |
| `W2M_*` | wind speed at 2 m (m/s) |
| `holiday`, `Holiday_ID` | national holiday indicator / identifier |
| `school` | school period indicator |
""")
code(r"""
KAGGLE_ID = "ernestojaguilar/shortterm-electricity-load-forecasting-panama"

def find_file(d, pattern):
    hits = sorted(glob.glob(str(Path(d) / "**" / pattern), recursive=True))
    return Path(hits[0]) if hits else None

def locate_data():
    for d in ["data", "../data", "/content/data", "/content/drive/MyDrive/Panama_STLF/data"]:
        if Path(d).exists() and find_file(d, "continuous*dataset*.csv"):
            return Path(d)
    try:
        import kagglehub
        return Path(kagglehub.dataset_download(KAGGLE_ID))
    except Exception as e:
        print("Automatic Kaggle download failed:", e)
    if IN_COLAB:
        from google.colab import files
        print("Please upload 'continuous dataset.csv' and 'weekly pre-dispatch forecast.csv' (from the Kaggle page).")
        d = Path("/content/data"); d.mkdir(exist_ok=True)
        for name, content in files.upload().items():
            (d / name).write_bytes(content)
        return d
    raise FileNotFoundError("Dataset not found. Download it from Kaggle into ./data")

DATA_DIR = locate_data()
F_LOAD = find_file(DATA_DIR, "continuous*dataset*.csv")
F_PRE = find_file(DATA_DIR, "weekly*pre*dispatch*.csv")
print("load file        :", F_LOAD)
print("pre-dispatch file:", F_PRE)
""")
code(r"""
TARGET = "nat_demand"
CITIES = {"toc": "Tocumen (Panama City)", "san": "Santiago", "dav": "David"}
WEATHER_VARS = ["T2M", "QV2M", "TQL", "W2M"]
WEATHER_COLS = [f"{v}_{c}" for c in CITIES for v in WEATHER_VARS]

raw = pd.read_csv(F_LOAD, parse_dates=["datetime"]).set_index("datetime").sort_index()
print(f"raw shape {raw.shape} | {raw.index.min()} -> {raw.index.max()}")
print("duplicated timestamps:", int(raw.index.duplicated().sum()), "| missing values:", int(raw.isna().sum().sum()))

df = raw[~raw.index.duplicated(keep="first")].asfreq("h")
print("missing hours after regularising to an hourly grid:", int(df[TARGET].isna().sum()))
num_cols = df.select_dtypes("number").columns
df[num_cols] = df[num_cols].interpolate(limit=6).ffill().bfill()

# Blackouts are supply failures, not demand behaviour (e.g. the national outage of 20-Jan-2019, ~85 MW).
# Rule: an hour below 60% of the centred one-week rolling median is treated as an outlier and interpolated.
df["nat_demand_raw"] = df[TARGET]
weekly_median = df[TARGET].rolling(168, center=True, min_periods=24).median()
df["outlier"] = df[TARGET] < 0.6 * weekly_median
print("outlier hours:", int(df["outlier"].sum()))
display(df.loc[df["outlier"], ["nat_demand_raw"]].assign(weekly_median=weekly_median[df["outlier"]]).round(1))
df.loc[df["outlier"], TARGET] = np.nan
df[TARGET] = df[TARGET].interpolate()

# Official week-ahead pre-dispatch forecast (CND)
pre = pd.read_csv(F_PRE, encoding="utf-8-sig")
try:
    pre["datetime"] = pd.to_datetime(pre["datetime"], format="%m/%d/%Y %H:%M")
except Exception:
    pre["datetime"] = pd.to_datetime(pre["datetime"])
PREDISPATCH = pre.drop_duplicates("datetime").set_index("datetime")["load_forecast"]
print(f"pre-dispatch forecast: {len(PREDISPATCH)} hours, {PREDISPATCH.index.min()} -> {PREDISPATCH.index.max()}")
""")
code(r"""
def add_calendar(d):
    d = d.copy(); idx = d.index
    d["hour_sin"], d["hour_cos"] = np.sin(2*np.pi*idx.hour/24), np.cos(2*np.pi*idx.hour/24)
    d["dow_sin"],  d["dow_cos"]  = np.sin(2*np.pi*idx.dayofweek/7), np.cos(2*np.pi*idx.dayofweek/7)
    d["doy_sin"],  d["doy_cos"]  = np.sin(2*np.pi*(idx.dayofyear-1)/365.25), np.cos(2*np.pi*(idx.dayofyear-1)/365.25)
    d["weekend"] = (idx.dayofweek >= 5).astype(float)
    d["holiday"] = d["holiday"].astype(float)
    d["school"] = d["school"].astype(float)
    return d

CAL_COLS = ["hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos", "weekend", "holiday", "school"]
df = add_calendar(df)
IDX = df.index
T_TRAIN_END, T_VAL_END, T_COVID = map(pd.Timestamp, (CFG["train_end"], CFG["val_end"], CFG["covid_start"]))
SPLIT = {"train": np.asarray(IDX <= T_TRAIN_END),
         "val": np.asarray((IDX > T_TRAIN_END) & (IDX <= T_VAL_END)),
         "test": np.asarray(IDX > T_VAL_END)}
split_tab = pd.DataFrame({s: {"start": IDX[m][0], "end": IDX[m][-1], "hours": int(m.sum()),
                              "mean load (MW)": df.loc[m, TARGET].mean()} for s, m in SPLIT.items()}).T
display(split_tab)
display(df[[TARGET] + WEATHER_COLS + ["holiday", "school"]].describe().T.round(3))
""")

# =========================================================================== #
md(r"""
## 4. Exploratory data analysis
""")
code(r"""
y = df[TARGET]
fig, ax = plt.subplots(figsize=(15, 4.2))
ax.plot(y.index, y, lw=.25, color="#1f77b4", alpha=.7)
ax.plot(y.resample("W").mean(), color="black", lw=1.4, label="weekly mean")
ax.axvspan(IDX[0], T_TRAIN_END, color="tab:green", alpha=.06, label="train")
ax.axvspan(T_TRAIN_END, T_VAL_END, color="tab:orange", alpha=.13, label="validation")
ax.axvspan(T_VAL_END, IDX[-1], color="tab:red", alpha=.07, label="test")
ax.axvline(T_COVID, color="tab:red", ls="--", lw=1); ax.text(T_COVID, y.max()*.98, "  COVID-19 lockdown", color="tab:red", fontsize=9, va="top")
o = df[df["outlier"]]
ax.scatter(o.index, o["nat_demand_raw"], color="red", s=8, zorder=5, label="blackout hours (cleaned)")
ax.set_ylabel("MW"); ax.set_title("Figure 1 - Hourly national electricity demand of Panama with the chronological split")
ax.legend(loc="lower left", ncol=5, fontsize=8)
finish(fig, "fig01_series")
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={"width_ratios": [2.2, 1]})
prof = y.groupby([IDX.dayofweek, IDX.hour]).mean().unstack()
prof.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
sns.heatmap(prof, cmap="viridis", ax=axes[0], cbar_kws={"label": "MW"})
axes[0].set_xlabel("hour of day"); axes[0].set_ylabel(""); axes[0].set_title("Figure 2a - Mean demand by weekday and hour")
pc = df[IDX < T_COVID].copy()
pc["day type"] = np.select([pc["holiday"] == 1, pc["weekend"] == 1], ["holiday", "weekend"], "working day")
for k, g in pc.groupby("day type"):
    axes[1].plot(g.groupby(g.index.hour)[TARGET].mean(), marker=".", label=k)
axes[1].set_xlabel("hour of day"); axes[1].set_ylabel("MW"); axes[1].legend(); axes[1].set_title("Figure 2b - Daily profile by day type")
finish(fig, "fig02_profiles")
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(15, 4))
sns.boxplot(x=IDX.month, y=y.values, ax=axes[0], color="#9ecae1", fliersize=.5)
axes[0].set_xlabel("month"); axes[0].set_ylabel("MW"); axes[0].set_title("Figure 3a - Seasonality by month")
sns.boxplot(x=IDX.year, y=y.values, ax=axes[1], color="#a1d99b", fliersize=.5)
axes[1].set_xlabel("year"); axes[1].set_title("Figure 3b - Year-on-year growth (2020: COVID-19)")
finish(fig, "fig03_month_year")

yr = y.groupby(IDX.year).mean(); print("Mean load by year (MW):", yr.round(1).to_dict())
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
pcd = df[IDX < T_COVID]
for a, (c, cname) in zip(axes, CITIES.items()):
    a.hexbin(pcd[f"T2M_{c}"], pcd[TARGET], gridsize=45, cmap="magma_r", mincnt=1)
    r = pcd[[f"T2M_{c}", TARGET]].corr().iloc[0, 1]
    a.set_title(f"{cname}  (Pearson r = {r:.2f})", fontsize=10); a.set_xlabel("temperature at 2 m (°C)")
axes[0].set_ylabel("demand (MW)")
fig.suptitle("Figure 4 - Temperature vs demand (pre-COVID)", fontweight="bold")
finish(fig, "fig04_temperature")
""")
code(r"""
lags = np.arange(1, 24*15)
yc = (y - y.mean()).to_numpy()
acf = np.array([np.corrcoef(yc[:-k], yc[k:])[0, 1] for k in lags])
fig, axes = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={"width_ratios": [1.6, 1]})
axes[0].plot(lags, acf, lw=1.2)
for k in (24, 168, 336):
    axes[0].axvline(k, color="grey", ls=":", lw=.9); axes[0].text(k, 1.0, f" {k}h", fontsize=8, va="top")
axes[0].set_xlabel("lag (hours)"); axes[0].set_ylabel("autocorrelation"); axes[0].set_title("Figure 5a - Autocorrelation of demand")
cols = [TARGET] + WEATHER_COLS + ["holiday", "school", "weekend"]
corr_t = df.loc[IDX < T_COVID, cols].corr()[TARGET].drop(TARGET).sort_values()
axes[1].barh(corr_t.index, corr_t.values, color=np.where(corr_t.values > 0, "#d62728", "#1f77b4"))
axes[1].set_title("Figure 5b - Correlation of each input with demand"); axes[1].set_xlabel("Pearson r")
finish(fig, "fig05_acf_corr")
print(f"ACF(24h) = {acf[23]:.3f}, ACF(168h) = {acf[167]:.3f}")
""")
code(r"""
wk = y.resample("W").mean()
fig, ax = plt.subplots(figsize=(13, 3.8))
for yy in (2017, 2018, 2019, 2020):
    s = wk[wk.index.year == yy]
    ax.plot(s.index.isocalendar().week.values, s.values, label=str(yy), lw=2.4 if yy == 2020 else 1.2)
ax.axvline(T_COVID.isocalendar().week, color="tab:red", ls="--", lw=1)
ax.set_xlabel("ISO week"); ax.set_ylabel("weekly mean (MW)"); ax.legend(ncol=4)
ax.set_title("Figure 6 - Structural break: COVID-19 lockdown from mid-March 2020")
finish(fig, "fig06_covid")
drop = 100 * (y["2020-03-15":"2020-06-27"].mean() / y["2019-03-15":"2019-06-27"].mean() - 1)
print(f"Mean demand 15 Mar - 27 Jun 2020 vs same period 2019: {drop:+.1f}%")
""")
md(r"""
**EDA findings.**
(i) Demand has strong **daily** and **weekly** cycles: the ACF peaks at 24 h and 168 h, and weekends and holidays are clearly lower (Fig. 2, 5a). This motivates a one-week lookback and explicit calendar features.
(ii) Demand rises steadily year on year, with a dry-season (Mar–May) maximum (Fig. 3).
(iii) Temperature is the weather variable most correlated with demand, reflecting the air-conditioning load in a tropical climate (Fig. 4, 5b).
(iv) The **COVID-19 lockdown** produced a sudden level shift (Fig. 6). This structural break falls in our test period, so it tests how robust the models are under distribution shift.
(v) A few hours are affected by blackouts (red points in Fig. 1). They are not demand behaviour, so they are interpolated.
""")

# =========================================================================== #
md(r"""
## 5. Problem formulation & feature engineering

Let $y_t$ be the load at hour $t$, $\mathbf{w}_t\in\mathbb{R}^{12}$ the weather vector and $\mathbf{c}_t\in\mathbb{R}^{9}$ the calendar vector. At forecast origin $t$, a model $f_\theta$ maps

$$\big(\underbrace{\{y_{\tau},\mathbf{w}_{\tau},\mathbf{c}_{\tau}\}_{\tau=t-L}^{t-1}}_{\text{past window, } L=168},\ \underbrace{\{\mathbf{w}_{\tau},\mathbf{c}_{\tau}\}_{\tau=t}^{t+H-1}}_{\text{known future covariates}}\big)\ \longmapsto\ (\hat y_t,\dots,\hat y_{t+H-1}),\qquad H=24 .$$

* **Direct multi-horizon** output: all 24 hours are predicted at once, so errors don't accumulate as they would in a recursive forecast.
* **Calendar features**: sine/cosine encodings of hour-of-day, day-of-week and day-of-year, plus weekend, holiday and school flags.
* **Scaling**: z-score for load and weather, with statistics computed on the **training period only** to prevent leakage.
* **Windows**: training uses *every* hourly origin whose 24 targets all fall in the training period (about 35k overlapping windows). Validation uses every hourly origin in H1-2019.
* **Test protocol**: operational day-ahead forecasting, i.e. one forecast issued at 00:00 for each test day, giving 363 days × 24 h. Per-horizon analysis uses all hourly test origins.
* **Assumption**: future weather is taken from the reanalysis, i.e. a *perfect weather forecast*. This is a common simplification. In operation, weather-forecast errors would add some error (see Limitations).
""")
code(r"""
def prepare(weather=True, calendar=True):
    cov = (WEATHER_COLS if weather else []) + (CAL_COLS if calendar else [])
    scale_cols = [TARGET] + WEATHER_COLS
    mu = df.loc[SPLIT["train"], scale_cols].mean(); sd = df.loc[SPLIT["train"], scale_cols].std()
    s = df[scale_cols + CAL_COLS].copy()
    s[scale_cols] = (s[scale_cols] - mu) / sd
    if not cov:
        s["const"] = 0.0; cov = ["const"]
    past_cols = [TARGET] + cov
    P = {"past_cols": past_cols, "fut_cols": cov, "mu": float(mu[TARGET]), "sd": float(sd[TARGET]),
         "np_past": s[past_cols].to_numpy(np.float32), "np_fut": s[cov].to_numpy(np.float32),
         "np_y": s[TARGET].to_numpy(np.float32)}
    P["past"] = torch.tensor(P["np_past"], device=DEVICE)
    P["fut"] = torch.tensor(P["np_fut"], device=DEVICE)
    P["y"] = torch.tensor(P["np_y"], device=DEVICE)
    return P

def origins(split, lookback=L, daily=False, stride=1):
    m = SPLIT[split]
    pos = np.arange(lookback, len(IDX) - H + 1)
    pos = pos[m[pos] & m[pos + H - 1]]
    if daily:
        pos = pos[IDX[pos].hour == 0]
    return pos[::stride]

def gather(P, o, lookback=L):
    # o: LongTensor of origins on DEVICE -> (B,L,Fp), (B,H,Ff), (B,H)
    ip = o[:, None] + torch.arange(-lookback, 0, device=o.device)[None]
    ih = o[:, None] + torch.arange(H, device=o.device)[None]
    return P["past"][ip], P["fut"][ih], P["y"][ih]

P = prepare()
O_TR = origins("train", stride=CFG["train_stride"])
O_VA = origins("val")
O_TD = origins("test", daily=True)     # day-ahead protocol (00:00 issue time)
O_TH = origins("test")                 # every hourly origin (horizon analysis)
TS_TD = IDX[(O_TD[:, None] + np.arange(H)).ravel()]           # timestamps of daily test forecasts
def true_mw(o): return df[TARGET].to_numpy()[o[:, None] + np.arange(H)]
Y_VA, Y_TD, Y_TH = true_mw(O_VA), true_mw(O_TD), true_mw(O_TH)
def to_mw(z, P_=P): return z * P_["sd"] + P_["mu"]
print(f"features: past={len(P['past_cols'])}  future={len(P['fut_cols'])}")
print(f"windows : train={len(O_TR):,}  val={len(O_VA):,}  test days={len(O_TD)}  test hourly={len(O_TH):,}")
""")

# =========================================================================== #
md(r"""
## 6. Models

All deep models share one interface, `forward(x_past, x_fut) -> ŷ ∈ R^{B×24}`. The past tensor contains load, weather and calendar features. The future tensor contains only the known covariates.

| # | Model | Inductive bias / description |
|---|---|---|
| B1 | **Seasonal naive (24 h)** | $\hat y_{t+h}=y_{t+h-24}$ |
| B2 | **Seasonal naive (168 h)** | $\hat y_{t+h}=y_{t+h-168}$, same hour last week |
| B3 | **Ridge** | linear direct multi-output regression on 168 load lags and 24×21 future covariates |
| B4 | **XGBoost** | gradient-boosted trees with one model for all horizons. Inputs: horizon index, target-hour covariates, load 24/48/168 h before the target hour, and recent-load statistics. This is the method family of Aguilar Madrid & Antonio (2021) |
| D1 | **MLP** | 2 hidden layers on the flattened window, no temporal structure |
| D2 | **Seq2Seq LSTM** | a 2-layer LSTM encoder reads the past week. Its state initialises a 2-layer LSTM decoder driven by the 24 future covariate vectors |
| D3 | **Seq2Seq GRU** | same as D2 with GRU cells |
| D4 | **CNN-LSTM** | two 1-D convolutions (k=5) extract local shape features before the LSTM encoder–decoder |
| D5 | **TCN** | 7 residual blocks of dilated causal convolutions (d = 1…64, receptive field 255 h) over the joined past+future sequence |
| D6 | **Transformer** | pre-LN encoder (3 layers, 8 heads, d=128) over 192 tokens (168 past + 24 future, with the future load masked) and learned positional embeddings. Each future hour can attend to any past hour |
| E | **DL ensemble** | mean of D1–D6 (each already averaged over its seeds) |
""")
code(r"""
def concat_sequence(xp, xf):
    # joins past and future; future load = 0 (unknown) + an indicator channel
    B, Lp, _ = xp.shape; Hf = xf.shape[1]
    fut = torch.cat([xf.new_zeros(B, Hf, 1), xf], -1)
    seq = torch.cat([xp, fut], 1)
    flag = torch.cat([xp.new_zeros(B, Lp, 1), xp.new_ones(B, Hf, 1)], 1)
    return torch.cat([seq, flag], -1)

class MLP(nn.Module):
    def __init__(self, Lp, Fp, Ff, hidden=512, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(Lp*Fp + H*Ff, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden//2, H))
    def forward(self, xp, xf):
        return self.net(torch.cat([xp.flatten(1), xf.flatten(1)], 1))

class Seq2SeqRNN(nn.Module):
    def __init__(self, Fp, Ff, cell="lstm", hidden=128, layers=2, dropout=0.2, conv=False):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(Fp, 64, 5, padding=2), nn.ReLU(),
                                  nn.Conv1d(64, 64, 5, padding=2), nn.ReLU()) if conv else None
        rnn = nn.LSTM if cell == "lstm" else nn.GRU
        self.enc = rnn(64 if conv else Fp, hidden, layers, batch_first=True, dropout=dropout)
        self.dec = rnn(Ff, hidden, layers, batch_first=True, dropout=dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Linear(hidden//2, 1))
    def forward(self, xp, xf):
        if self.conv is not None:
            xp = self.conv(xp.transpose(1, 2)).transpose(1, 2)
        _, state = self.enc(xp)
        out, _ = self.dec(xf, state)
        return self.head(out).squeeze(-1)

class CausalBlock(nn.Module):
    def __init__(self, ch, k, d, dropout):
        super().__init__()
        self.pad = (k - 1) * d
        self.c1, self.c2 = nn.Conv1d(ch, ch, k, dilation=d), nn.Conv1d(ch, ch, k, dilation=d)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        z = self.drop(F.relu(self.c1(F.pad(x, (self.pad, 0)))))
        z = self.drop(F.relu(self.c2(F.pad(z, (self.pad, 0)))))
        return F.relu(x + z)

class TCN(nn.Module):
    def __init__(self, Fp, ch=64, k=3, dilations=(1, 2, 4, 8, 16, 32, 64), dropout=0.1):
        super().__init__()
        self.inp = nn.Conv1d(Fp + 1, ch, 1)
        self.blocks = nn.Sequential(*[CausalBlock(ch, k, d, dropout) for d in dilations])
        self.head = nn.Conv1d(ch, 1, 1)
    def forward(self, xp, xf):
        z = self.blocks(self.inp(concat_sequence(xp, xf).transpose(1, 2)))
        return self.head(z).squeeze(1)[:, -H:]

class TransformerForecaster(nn.Module):
    def __init__(self, Fp, Lp, d=128, heads=8, layers=3, ff=256, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(Fp + 1, d)
        self.pos = nn.Parameter(torch.randn(1, Lp + H, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm, self.head = nn.LayerNorm(d), nn.Linear(d, 1)
    def forward(self, xp, xf):
        z = self.enc(self.inp(concat_sequence(xp, xf)) + self.pos)
        return self.head(self.norm(z[:, -H:])).squeeze(-1)

DL_MODELS = ["MLP", "LSTM", "GRU", "CNN-LSTM", "TCN", "Transformer"]

def build(name, P_, lookback=L):
    Fp, Ff = len(P_["past_cols"]), len(P_["fut_cols"])
    return {"MLP": lambda: MLP(lookback, Fp, Ff),
            "LSTM": lambda: Seq2SeqRNN(Fp, Ff, "lstm"),
            "GRU": lambda: Seq2SeqRNN(Fp, Ff, "gru"),
            "CNN-LSTM": lambda: Seq2SeqRNN(Fp, Ff, "lstm", conv=True),
            "TCN": lambda: TCN(Fp),
            "Transformer": lambda: TransformerForecaster(Fp, lookback)}[name]().to(DEVICE)

n_params = {m: sum(p.numel() for p in build(m, P).parameters()) for m in DL_MODELS}
display(pd.Series(n_params, name="trainable parameters").to_frame().style.format("{:,}"))
""")

# =========================================================================== #
md(r"""
## 7. Training protocol

* **Loss**: MSE on the standardised load. **Optimiser**: AdamW (lr = 1e-3, weight decay = 1e-5), batch size 256, gradient-norm clipping at 1.0.
* **Schedule**: `ReduceLROnPlateau` (factor 0.5, patience 3) on the validation loss. **Early stopping** with patience 8 (maximum 60 epochs). The weights with the best validation loss are restored.
* **Seeds**: every deep model is trained with seeds {0, 1, 2}. We report the mean ± std of the test metrics, and use the *seed-averaged* forecast for plots and tests.
* **Model selection** (choosing the best architecture, the ablation target and the conformal calibration) uses the **validation set only**. The test set is touched once, for the final evaluation.
* **Metrics**: MAPE, MAE, RMSE and R² in MW, computed on the original scale.
""")
code(r"""
def run_epoch(model, P_, o_np, lookback, opt=None, bs=CFG["batch_size"]):
    train = opt is not None
    model.train(train)
    o = torch.as_tensor(o_np, device=DEVICE)
    if train:
        o = o[torch.randperm(len(o), device=DEVICE)]
    step = bs if train else 4096
    total = 0.0
    with torch.set_grad_enabled(train):
        for i in range(0, len(o), step):
            xp, xf, yb = gather(P_, o[i:i + step], lookback)
            loss = F.mse_loss(model(xp, xf), yb)
            if train:
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"]); opt.step()
            total += loss.item() * len(yb)
    return total / len(o)

@torch.no_grad()
def predict(model, P_, o_np, lookback=L):
    model.eval()
    o = torch.as_tensor(o_np, device=DEVICE)
    return np.concatenate([model(*gather(P_, o[i:i + 4096], lookback)[:2]).float().cpu().numpy()
                           for i in range(0, len(o), 4096)])

def train_dl(name, seed, P_=P, lookback=L, o_tr=None, o_va=None, max_epochs=None, tag=""):
    set_seed(seed)
    o_tr = O_TR if o_tr is None else o_tr
    o_va = O_VA if o_va is None else o_va
    model = build(name, P_, lookback)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=CFG["lr_factor"], patience=CFG["lr_patience"])
    hist, best, best_state, bad, t0 = {"train": [], "val": [], "lr": []}, np.inf, None, 0, time.time()
    for ep in range(1, (max_epochs or CFG["max_epochs"]) + 1):
        tr = run_epoch(model, P_, o_tr, lookback, opt)
        va = run_epoch(model, P_, o_va, lookback)
        sched.step(va)
        hist["train"].append(tr); hist["val"].append(va); hist["lr"].append(opt.param_groups[0]["lr"])
        if va < best - 1e-6:
            best, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= CFG["patience"]:
            break
    model.load_state_dict(best_state)
    secs = time.time() - t0
    print(f"  {name:<12}{tag:<18} seed {seed}: {ep:>2} epochs, best val MSE {best:.4f}, {secs:6.1f}s")
    return model, {"hist": hist, "time": secs, "epochs": ep, "best_val": best}
""")
code(r"""
class SeasonalNaive:
    def __init__(self, lag): self.lag = lag
    def fit(self, *a): return self
    def predict(self, o): return P["np_y"][o[:, None] + np.arange(H) - self.lag]

class RidgeDirect:
    def __init__(self, alpha=10.0): self.m = Ridge(alpha=alpha)
    def X(self, o):
        lag = P["np_y"][o[:, None] + np.arange(-L, 0)]
        fut = P["np_fut"][o[:, None] + np.arange(H)].reshape(len(o), -1)
        return np.concatenate([lag, fut], 1)
    def fit(self, o, o_va=None):
        self.m.fit(self.X(o), P["np_y"][o[:, None] + np.arange(H)]); return self
    def predict(self, o): return self.m.predict(self.X(o))

GBM_FEATURES = (["horizon"] + [f"fut_{c}" for c in P["fut_cols"]] +
                ["load_tgt-24h", "load_tgt-48h", "load_tgt-168h", "load_t-1", "load_t-2",
                 "mean_last24", "max_last24", "min_last24"])

class GBMForecaster:
    def __init__(self):
        if HAS_XGB:
            self.m = xgb.XGBRegressor(n_estimators=CFG["gbm_rounds"], learning_rate=0.03, max_depth=8,
                                      min_child_weight=5, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                                      tree_method="hist", device="cuda" if DEVICE.type == "cuda" else "cpu",
                                      early_stopping_rounds=100, eval_metric="rmse", random_state=0, verbosity=0)
        else:
            self.m = HistGradientBoostingRegressor(max_iter=CFG["gbm_rounds"], learning_rate=0.05,
                                                   max_leaf_nodes=63, random_state=0)
    def X(self, o):
        yv, fut = P["np_y"], P["np_fut"]
        t = np.repeat(o, H); h = np.tile(np.arange(H), len(o)); tgt = t + h
        last = yv[t[:, None] - np.arange(1, 25)[None]]
        return np.column_stack([h, fut[tgt], yv[tgt-24], yv[tgt-48], yv[tgt-168], yv[t-1], yv[t-2],
                                last.mean(1), last.max(1), last.min(1)]).astype(np.float32)
    def Y(self, o): return P["np_y"][(o[:, None] + np.arange(H)).ravel()]
    def fit(self, o, o_va):
        if HAS_XGB:
            self.m.fit(self.X(o), self.Y(o), eval_set=[(self.X(o_va), self.Y(o_va))], verbose=False)
        else:
            self.m.fit(self.X(o), self.Y(o))
        return self
    def predict(self, o): return self.m.predict(self.X(o)).reshape(len(o), H)

GBM_NAME = "XGBoost" if HAS_XGB else "GBM"
BASELINES = {"Seasonal naive (24h)": SeasonalNaive(24), "Seasonal naive (168h)": SeasonalNaive(168),
             "Ridge": RidgeDirect(), GBM_NAME: GBMForecaster()}
""")

# =========================================================================== #
md(r"""
## 8. Experiments

The next cell trains the four baselines once (they are deterministic) and each deep model with three seeds. For every run we store the forecasts on the validation set, the day-ahead test set and the hourly test set. Checkpoints are saved to `outputs/checkpoints/`.
""")
code(r"""
RUNS = {}   # model -> list of dicts with scaled predictions per run
t_all = time.time()
print("Baselines")
for name, m in BASELINES.items():
    t0 = time.time(); m.fit(O_TR, O_VA)
    RUNS[name] = [{"val": m.predict(O_VA), "td": m.predict(O_TD), "th": m.predict(O_TH),
                   "time": time.time() - t0, "params": None}]
    print(f"  {name:<22} fitted in {time.time() - t0:6.1f}s")

print("\nDeep models")
HISTS = {}
for name in DL_MODELS:
    RUNS[name] = []
    for seed in CFG["seeds"]:
        model, info = train_dl(name, seed)
        torch.save(model.state_dict(), CKPT / f"{name}_seed{seed}.pt")
        RUNS[name].append({"val": predict(model, P, O_VA), "td": predict(model, P, O_TD),
                           "th": predict(model, P, O_TH), "params": n_params[name], **info})
        HISTS.setdefault(name, info["hist"])
        del model
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
print(f"\nAll models trained in {(time.time() - t_all)/60:.1f} min")
""")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for name, h in HISTS.items():
    axes[0].plot(h["train"], color=COLORS[name], label=name); axes[1].plot(h["val"], color=COLORS[name], label=name)
for a, t in zip(axes, ("training loss", "validation loss")):
    a.set_yscale("log"); a.set_xlabel("epoch"); a.set_ylabel("MSE (standardised)"); a.set_title(f"Figure 7 - {t} (seed 0)")
axes[1].legend(ncol=2, fontsize=8)
finish(fig, "fig07_training_curves")
""")

# =========================================================================== #
md("## 9. Results")
code(r"""
def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float).ravel(), np.asarray(y_pred, float).ravel()
    ok = ~np.isnan(y_pred); y_true, y_pred = y_true[ok], y_pred[ok]
    e = y_pred - y_true
    return {"MAPE": 100*np.mean(np.abs(e)/y_true), "MAE": np.mean(np.abs(e)), "RMSE": np.sqrt(np.mean(e**2)),
            "R2": 1 - np.sum(e**2)/np.sum((y_true - y_true.mean())**2)}

# seed-averaged forecasts (MW)
ENS = {n: {k: to_mw(np.mean([r[k] for r in runs], 0)) for k in ("val", "td", "th")} for n, runs in RUNS.items()}
ENS["DL ensemble"] = {k: np.mean([ENS[m][k] for m in DL_MODELS], 0) for k in ("val", "td", "th")}
pd_fc = PREDISPATCH.reindex(TS_TD).to_numpy().reshape(-1, H)
ENS["Pre-dispatch (CND)"] = {"val": None, "td": pd_fc, "th": None}

MASK = {"Test (full)": np.ones(len(TS_TD), bool), "Pre-COVID": np.asarray(TS_TD < T_COVID), "COVID": np.asarray(TS_TD >= T_COVID)}
TYPE = {**{b: "baseline" for b in BASELINES}, **{m: "deep" for m in DL_MODELS},
        "DL ensemble": "ensemble", "Pre-dispatch (CND)": "operator (week-ahead)"}

rows = []
for name, e in ENS.items():
    r = {"Model": name, "Type": TYPE[name]}
    r["Val MAPE"] = metrics(Y_VA, e["val"])["MAPE"] if e["val"] is not None else np.nan
    full = metrics(Y_TD, e["td"])
    r.update({"Test MAPE": full["MAPE"], "Test MAE": full["MAE"], "Test RMSE": full["RMSE"], "Test R2": full["R2"]})
    if name in RUNS and len(RUNS[name]) > 1:
        per_seed = [metrics(Y_TD, to_mw(x["td"]))["MAPE"] for x in RUNS[name]]
        r["MAPE seed mean"], r["MAPE seed std"] = np.mean(per_seed), np.std(per_seed, ddof=1)
    for p in ("Pre-COVID", "COVID"):
        r[f"{p} MAPE"] = metrics(Y_TD.ravel()[MASK[p]], e["td"].ravel()[MASK[p]])["MAPE"]
    if name in RUNS:
        r["Params"] = RUNS[name][0]["params"]
        r["Train time/run (s)"] = np.mean([x["time"] for x in RUNS[name]])
    rows.append(r)
RESULTS = pd.DataFrame(rows).set_index("Model").sort_values("Test MAPE")
save_table(RESULTS, "table1_main_results")

BEST_DL = min(DL_MODELS, key=lambda m: RESULTS.loc[m, "Val MAPE"])   # chosen on VALIDATION, not test
print("Best deep model selected on validation MAPE:", BEST_DL)
fmt = {c: "{:.2f}" for c in RESULTS.columns if "MAPE" in c}
fmt.update({"Test MAE": "{:.1f}", "Test RMSE": "{:.1f}", "Test R2": "{:.3f}", "Params": "{:,.0f}", "Train time/run (s)": "{:.0f}"})
display(Markdown("**Table 1 - Day-ahead forecasting performance on the test year (Jul 2019 - Jun 2020).** "
                 f"Point metrics use the seed-averaged forecast; *seed mean/std* are over the {len(CFG['seeds'])} individual runs."))
display(RESULTS.style.format(fmt, na_rep="-").background_gradient(subset=["Test MAPE"], cmap="RdYlGn_r"))
""")
code(r"""
order = RESULTS.index.tolist()
fig, axes = plt.subplots(1, 3, figsize=(16, 0.42*len(order) + 1.5), sharey=True)
for a, col in zip(axes, ["Test MAPE", "Pre-COVID MAPE", "COVID MAPE"]):
    v = RESULTS[col]
    err = RESULTS["MAPE seed std"].fillna(0) if col == "Test MAPE" and "MAPE seed std" in RESULTS else None
    a.barh(order, v, xerr=err, color=[COLORS.get(m, "#555") for m in order], capsize=3)
    for i, x in enumerate(v):
        a.text(x + 0.05, i, f"{x:.2f}", va="center", fontsize=8)
    a.set_title(col.replace("MAPE", "MAPE (%)")); a.invert_yaxis() if a is axes[0] else None
fig.suptitle("Figure 8 - Day-ahead MAPE by model and test sub-period (error bars: ±1 std over seeds)", fontweight="bold")
finish(fig, "fig08_mape_bars")
""")
code(r"""
fig, ax = plt.subplots(figsize=(11, 4.5))
show_h = ["Seasonal naive (168h)", "Ridge", GBM_NAME] + DL_MODELS + ["DL ensemble"]
for name in show_h:
    mape_h = (np.abs(ENS[name]["th"] - Y_TH) / Y_TH * 100).mean(0)
    ax.plot(np.arange(1, H + 1), mape_h, marker=".", color=COLORS.get(name), label=name,
            lw=2.4 if name in (BEST_DL, "DL ensemble") else 1.2)
ax.set_xlabel("forecast horizon (hours ahead)"); ax.set_ylabel("MAPE (%)")
ax.set_title("Figure 9 - Error as a function of the horizon (all hourly test origins)")
ax.legend(ncol=3, fontsize=8)
finish(fig, "fig09_horizon")
""")
code(r"""
def plot_week(start, title, name, models, band=None):
    s = pd.Timestamp(start); m = (TS_TD >= s) & (TS_TD < s + pd.Timedelta(days=7))
    fig, ax = plt.subplots(figsize=(15, 4.3))
    ax.plot(TS_TD[m], Y_TD.ravel()[m], color="black", lw=2.2, label="Actual")
    if band is not None:
        lo, hi = band
        ax.fill_between(TS_TD[m], lo.ravel()[m], hi.ravel()[m], color=COLORS[BEST_DL], alpha=.15, label="90% conformal interval")
    for k in models:
        ax.plot(TS_TD[m], ENS[k]["td"].ravel()[m], lw=1.3, color=COLORS.get(k), label=k)
    for d in pd.date_range(s, periods=7, freq="D"):
        if df.loc[d, "holiday"] == 1:
            ax.axvspan(d, d + pd.Timedelta(hours=23), color="gold", alpha=.15)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d-%b")); ax.set_ylabel("MW"); ax.set_title(title)
    ax.legend(ncol=5, fontsize=8, loc="best", frameon=True, framealpha=.85)
    finish(fig, name)

CMP = [BEST_DL, "DL ensemble", GBM_NAME, "Pre-dispatch (CND)"]
plot_week("2019-11-01", "Figure 10a - Week with national holidays (3-5 Nov 2019, shaded)", "fig10a_week_holidays", CMP)
plot_week("2020-01-13", "Figure 10b - Regular week (13-19 Jan 2020)", "fig10b_week_regular", CMP)
plot_week("2020-03-16", "Figure 10c - Onset of the COVID-19 lockdown (16-22 Mar 2020)", "fig10c_week_covid", CMP)
""")
code(r"""
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
yt, yp = Y_TD.ravel(), ENS[BEST_DL]["td"].ravel()
axes[0].scatter(yt, yp, s=2, alpha=.25, color=COLORS[BEST_DL]); lo, hi = yt.min(), yt.max()
axes[0].plot([lo, hi], [lo, hi], "k--", lw=1); axes[0].set_xlabel("actual (MW)"); axes[0].set_ylabel("predicted (MW)")
axes[0].set_title(f"Figure 11a - {BEST_DL}: predicted vs actual")
hours = TS_TD.hour
for k in [BEST_DL, GBM_NAME, "Seasonal naive (168h)", "Pre-dispatch (CND)"]:
    ape = pd.Series(np.abs(ENS[k]["td"].ravel() - yt) / yt * 100)
    axes[1].plot(ape.groupby(hours).mean(), marker=".", color=COLORS.get(k), label=k)
    axes[2].plot(ape.groupby(TS_TD.to_period("M")).mean().values, marker="o", color=COLORS.get(k), label=k)
axes[1].set_xlabel("hour of day"); axes[1].set_ylabel("MAPE (%)"); axes[1].set_title("Figure 11b - Error by hour of day"); axes[1].legend(fontsize=8)
months = TS_TD.to_period("M").unique()
axes[2].set_xticks(range(len(months))); axes[2].set_xticklabels([m.strftime("%b%y") for m in months], rotation=60, fontsize=8)
axes[2].axvline(list(months).index(pd.Period(T_COVID, "M")) - 0.5, color="tab:red", ls="--", lw=1)
axes[2].set_ylabel("MAPE (%)"); axes[2].set_title("Figure 11c - Monthly error")
finish(fig, "fig11_error_analysis")

hol = df["holiday"].reindex(TS_TD).to_numpy() == 1
day_tab = pd.DataFrame({k: {"holidays": metrics(yt[hol], ENS[k]["td"].ravel()[hol])["MAPE"],
                            "non-holidays": metrics(yt[~hol], ENS[k]["td"].ravel()[~hol])["MAPE"]}
                        for k in [BEST_DL, "DL ensemble", GBM_NAME, "Seasonal naive (168h)", "Pre-dispatch (CND)"]}).T
save_table(day_tab, "table2_holiday_mape")
display(Markdown(f"**Table 2 - MAPE (%) on holidays ({hol.sum()//24} days) vs. other days.**")); display(day_tab.round(2))
""")
code(r"""
if HAS_XGB:
    imp = pd.Series(BASELINES[GBM_NAME].m.feature_importances_, index=GBM_FEATURES).sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(imp.index, imp.values, color=COLORS["XGBoost"]); ax.set_xlabel("gain-based importance")
    ax.set_title("Figure 12 - XGBoost feature importance (top 15)")
    finish(fig, "fig12_xgb_importance")
""")

# =========================================================================== #
md(r"""
## 10. Statistical significance — Diebold–Mariano test

To check whether differences in accuracy are real or due to chance, we apply the **Diebold–Mariano (DM) test** [Diebold & Mariano, 1995] with the Harvey–Leybourne–Newbold small-sample correction. The loss is the absolute error. Forecasts within the same day share an origin, so the autocovariance of the loss differential is estimated with $h-1 = 23$ lags. A negative statistic means the *row model is more accurate than the reference*.
""")
code(r"""
def dm_test(e_a, e_b, h=H):
    d = np.abs(e_a) - np.abs(e_b); n = len(d); dbar = d.mean()
    gam = [np.sum((d[k:] - dbar) * (d[:n - k] - dbar)) / n for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / n
    if var <= 0:
        var = gam[0] / n
    stat = dbar / np.sqrt(var) * np.sqrt((n + 1 - 2*h + h*(h - 1)/n) / n)
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)

def dm_table(ref):
    out = {}
    e_ref = ENS[ref]["td"].ravel() - Y_TD.ravel()
    for k in ENS:
        if k == ref:
            continue
        e_k = ENS[k]["td"].ravel() - Y_TD.ravel(); ok = ~np.isnan(e_k)
        s, p = dm_test(e_k[ok], e_ref[ok])
        out[k] = {"DM statistic": s, "p-value": p,
                  "verdict (5%)": "better than ref" if (p < .05 and s < 0) else "worse than ref" if (p < .05 and s > 0) else "no significant difference"}
    return pd.DataFrame(out).T

DM = dm_table(BEST_DL)
save_table(DM, "table3_diebold_mariano")
display(Markdown(f"**Table 3 - Diebold-Mariano tests against the selected deep model ({BEST_DL}).**"))
display(DM.style.format({"DM statistic": "{:.2f}", "p-value": "{:.2e}"}))
""")

# =========================================================================== #
md(r"""
## 11. Uncertainty quantification — split conformal prediction

Point forecasts give no measure of risk. We wrap the selected deep model in **split conformal prediction** [Vovk et al., 2005; Angelopoulos & Bates, 2023]. For each horizon $h$, the $(1-\alpha)$ empirical quantile $q_h$ of the absolute *validation* residuals defines the interval $[\hat y_{t+h}-q_h,\ \hat y_{t+h}+q_h]$. Under exchangeability this interval has marginal coverage of at least $1-\alpha$. The COVID-19 break violates exchangeability, so we expect, and measure, a loss of coverage in that sub-period.
""")
code(r"""
def conformal(name, alpha):
    res = np.abs(Y_VA - ENS[name]["val"]); n = len(res)
    q = np.quantile(res, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), axis=0)
    return ENS[name]["td"] - q, ENS[name]["td"] + q, q

rows = []
for alpha in (0.2, 0.1, 0.05):
    lo, hi, q = conformal(BEST_DL, alpha)
    inside = (Y_TD >= lo) & (Y_TD <= hi)
    r = {"nominal coverage": 1 - alpha, "mean width (MW)": float(np.mean(hi - lo))}
    for p, m in MASK.items():
        r[f"coverage {p}"] = inside.ravel()[m].mean()
    rows.append(r)
CONF = pd.DataFrame(rows).set_index("nominal coverage")
save_table(CONF, "table4_conformal")
display(Markdown(f"**Table 4 - Empirical coverage of split-conformal intervals for {BEST_DL}.**")); display(CONF.round(3))
lo90, hi90, _ = conformal(BEST_DL, 0.1)
plot_week("2020-01-13", f"Figure 13a - {BEST_DL} with 90% conformal prediction interval (regular week)", "fig13a_conformal_regular", [BEST_DL], band=(lo90, hi90))
plot_week("2020-03-23", f"Figure 13b - {BEST_DL} with 90% conformal prediction interval (lockdown week)", "fig13b_conformal_covid", [BEST_DL], band=(lo90, hi90))
""")

# =========================================================================== #
md(r"""
## 12. Ablation study

Using the architecture selected on validation, we retrain (seed 0) with one factor changed at a time:
(a) without weather inputs, (b) without calendar inputs, (c) with past load only, and (d) with lookback windows of 48 h and 336 h instead of 168 h.
""")
code(r"""
ABL = []
base_run = RUNS[BEST_DL][CFG["seeds"].index(CFG["ablation_seed"])]
ABL.append({"Variant": "Full model (weather + calendar, L=168)", **metrics(Y_TD, to_mw(base_run["td"])),
            "Val MAPE": metrics(Y_VA, to_mw(base_run["val"]))["MAPE"]})
variants = [("- weather", dict(weather=False), L), ("- calendar", dict(calendar=False), L),
            ("load only", dict(weather=False, calendar=False), L),
            ("lookback 48 h", {}, 48), ("lookback 336 h", {}, 336)]
for label, kw, lb in variants:
    Pv = prepare(**kw) if kw else P
    o_tr = origins("train", lookback=lb, stride=CFG["train_stride"]); o_va = origins("val", lookback=lb)
    model, _ = train_dl(BEST_DL, CFG["ablation_seed"], Pv, lb, o_tr, o_va, tag=f"[{label}]")
    ABL.append({"Variant": label, **metrics(Y_TD, to_mw(predict(model, Pv, O_TD, lb), Pv)),
                "Val MAPE": metrics(true_mw(o_va), to_mw(predict(model, Pv, o_va, lb), Pv))["MAPE"]})
    del model
ABL = pd.DataFrame(ABL).set_index("Variant")
ABL["Δ Test MAPE vs full"] = ABL["MAPE"] - ABL["MAPE"].iloc[0]
save_table(ABL, "table5_ablation")
display(Markdown(f"**Table 5 - Ablation of {BEST_DL} (seed {CFG['ablation_seed']}).**"))
display(ABL.style.format({"MAPE": "{:.2f}", "MAE": "{:.1f}", "RMSE": "{:.1f}", "R2": "{:.3f}", "Val MAPE": "{:.2f}", "Δ Test MAPE vs full": "{:+.2f}"}))
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.barh(ABL.index, ABL["MAPE"], color=["#444"] + [COLORS[BEST_DL]] * (len(ABL) - 1)); ax.invert_yaxis()
for i, v in enumerate(ABL["MAPE"]):
    ax.text(v + 0.03, i, f"{v:.2f}%", va="center", fontsize=9)
ax.set_xlabel("test MAPE (%)"); ax.set_title(f"Figure 14 - Ablation study ({BEST_DL})")
finish(fig, "fig14_ablation")
""")

# =========================================================================== #
md("## 13. Discussion, limitations & conclusion")
code(r"""
R = RESULTS
best_overall = R.drop(index="Pre-dispatch (CND)").index[0]
dl_rank = R.loc[DL_MODELS].sort_values("Test MAPE")
naive = R.loc["Seasonal naive (168h)", "Test MAPE"]
b = R.loc[BEST_DL]; g = R.loc[GBM_NAME]; pdcnd = R.loc["Pre-dispatch (CND)"]; ens = R.loc["DL ensemble"]
sig_vs_gbm = DM.loc[GBM_NAME]
cov90 = CONF.loc[0.9]
abl_w = ABL.loc["- weather", "Δ Test MAPE vs full"]; abl_c = ABL.loc["- calendar", "Δ Test MAPE vs full"]
txt = f'''
### Key findings (generated from this run)

* **RQ1 - deep learning vs baselines.** The best model overall on the test year is **{best_overall}** (MAPE {R.loc[best_overall, "Test MAPE"]:.2f}%).
  The selected deep model, **{BEST_DL}** (chosen on validation), reaches **{b["Test MAPE"]:.2f}%** MAPE / {b["Test MAE"]:.1f} MW MAE,
  compared with {g["Test MAPE"]:.2f}% for {GBM_NAME}, {naive:.2f}% for the weekly seasonal-naive forecast and **{pdcnd["Test MAPE"]:.2f}%** for the operator's week-ahead pre-dispatch forecast.
  Relative to the seasonal-naive forecast this is a {abs(100*(1 - b["Test MAPE"]/naive)):.0f}% error {"reduction" if b["Test MAPE"] < naive else "increase"}.
* **RQ2 - architectures.** Ranking of the deep models by test MAPE: {", ".join(f"{m} ({v:.2f}%)" for m, v in dl_rank["Test MAPE"].items())}.
  The DL ensemble scores {ens["Test MAPE"]:.2f}%. Diebold-Mariano, {GBM_NAME} vs {BEST_DL}: statistic {sig_vs_gbm["DM statistic"]:.2f}, p = {sig_vs_gbm["p-value"]:.1e} ({sig_vs_gbm["verdict (5%)"]}).
* **RQ3 - inputs.** Removing weather changes the test MAPE by {abl_w:+.2f} points, and removing calendar features by {abl_c:+.2f} points
  (lookback 48 h: {ABL.loc["lookback 48 h", "Δ Test MAPE vs full"]:+.2f}, lookback 336 h: {ABL.loc["lookback 336 h", "Δ Test MAPE vs full"]:+.2f}).
* **RQ4 - robustness.** For {BEST_DL}, MAPE rises from {b["Pre-COVID MAPE"]:.2f}% before the lockdown to {b["COVID MAPE"]:.2f}% during it.
  The 90% conformal interval (mean width {cov90["mean width (MW)"]:.0f} MW) covers {100*cov90["coverage Pre-COVID"]:.1f}% of hours pre-COVID and {100*cov90["coverage COVID"]:.1f}% during COVID.
'''
display(Markdown(txt))
_ = (OUT / "key_findings.md").write_text(txt, encoding="utf-8")
""")
md(r"""
### Discussion
*Numbers quoted below refer to the reference run (T4 GPU, seeds 0–2). A re-run can shift them by a few hundredths of a point; the auto-generated Key findings above always reflect the current run.*

**1. Two regimes, two different winners (RQ1).** The test year contains a stationary period (July 2019 – mid-March 2020, about 70% of the test hours) and the COVID-19 lockdown (mid-March – June 2020). The ranking of the models flips between the two (Fig. 8, Table 1):
* **Before the lockdown**, the recurrent seq2seq models and the deep ensemble are clearly the most accurate: GRU 2.84%, DL ensemble 2.86%, LSTM and CNN-LSTM 2.91%, TCN 2.99%. The best classical models reach 3.45% (Ridge) and 3.51% (XGBoost), the operator's pre-dispatch forecast 5.06%, and the weekly seasonal-naive forecast 6.01%. That is an error reduction of about 18% over the best classical model and about 44% over the operator. The selected CNN-LSTM is better than XGBoost and the operator in *every* month from July 2019 to February 2020 (Fig. 11c).
* **During the lockdown**, the same networks degrade to 8.4–12.2% MAPE. Meanwhile Ridge (5.57%), the operator (5.54%) and even the 24-hour naive forecast (4.96%) stay close to their usual error.

The lockdown covers about 30% of the test hours, so the full-year average is won by **Ridge (4.06%)**, followed by XGBoost (4.46%) and the TCN (4.60%). Model selection on the validation half-year pointed to the CNN-LSTM (validation MAPE 2.35%, the lowest of all single models). The selection could not anticipate the break. This is exactly the situation that a single in-distribution validation set cannot protect against.

**2. Why the deep models fail under the shift.** The errors are concentrated between 08:00 and 17:00 (Fig. 11b). The scatter plot in Fig. 11a shows a separate cloud of strong over-predictions (predicted 1,400–1,600 MW, actual 1,100–1,300 MW). The lockdown removed much of the commercial and office *daytime* load, while night-time load barely changed (Fig. 10c). Over four stationary years, the networks learned that the daytime peak is determined by hour of day, weekday, the school flag and temperature. During the lockdown those inputs still described a normal working day. The ablation confirms this reliance: **calendar features are the most important input group** (+1.01 MAPE points when removed, similar to using past load only, +0.97). **Weather adds almost nothing** once calendar and recent load are available (−0.04). A one-week lookback is sufficient: 48 h costs +0.12 points, and 336 h brings no gain (−0.02). Ridge, by contrast, is a linear map dominated by the 168 most recent load values. Its forecast moves almost one-for-one with recent demand, so it re-adapts within a week of a level shift. This is a concrete case of models relying on covariate→profile associations that stop holding under distribution shift. It agrees with Zeng et al. (2023), who found that strong linear baselines are hard to beat on time series.

**3. Architectures (RQ2).** Under stable conditions, the three recurrent seq2seq models lie within 0.07 MAPE points of each other, and the convolutional TCN is only slightly behind. Under the shift, the **non-recurrent** models degrade much less: TCN 8.60%, MLP 8.49% and Transformer 8.43%, against 11.3–12.2% for LSTM, CNN-LSTM and GRU. A plausible explanation is the structure of the decoder. In our seq2seq design, the recurrent decoder is driven *only* by the future calendar and weather sequence, so the learned profile dominates the output. The TCN, MLP and Transformer process past load and future covariates jointly. As a result, the TCN is the best deep model over the full year and is significantly better than the CNN-LSTM (Diebold–Mariano p ≈ 2·10⁻⁹, Table 3). The Transformer was neither the most accurate nor the most robust model, and at about 6 minutes per run it was 3–5× more expensive to train than the RNNs. With about 35,000 strongly overlapping windows, its weak temporal inductive bias is not compensated by data. The MLP is a cheap and surprisingly strong reference (4.76%, 14 s per run). Seed-to-seed standard deviations are small (0.03–0.18 MAPE points), so none of these rankings is a seed artefact.

**4. Comparison with the operator and with the literature.** Before the lockdown, every learned model beats CND's pre-dispatch forecast by a wide margin. This is consistent with Aguilar Madrid & Antonio (2021), who found XGBoost more accurate than the operator. Two caveats apply. First, the operator forecasts a week ahead, which is a harder task. Second, during the lockdown its stable error suggests that it may incorporate expert knowledge of the restrictions, which none of our models had. Over the full year, the Diebold–Mariano test cannot distinguish the operator from the CNN-LSTM (p = 0.70).

**5. Holidays.** Holidays almost double the error of the weekly naive forecast (11.1% vs 5.5%), but barely affect the learned models (CNN-LSTM 5.6% vs 5.4%, XGBoost 4.3% vs 4.5%; Table 2). The holiday and calendar inputs are therefore used effectively.

**6. Uncertainty (RQ4).** Split-conformal intervals calibrated on H1 2019 reach 83% empirical coverage at a nominal 90% before the lockdown. That is already somewhat below nominal, because the validation months were easier than the test months (validation MAPE 2.35% vs 2.91% on the pre-COVID test period). During the lockdown, coverage collapses to 36% (Table 4). The assumption that fails is exchangeability. *Adaptive* conformal inference (Gibbs & Candès, 2021), which recalibrates online from recent errors, is the principled remedy.

**Practical recommendation.** Under normal operating conditions, a recurrent seq2seq model or a small deep ensemble gives the most accurate day-ahead forecast, with roughly half the error of the official forecast. A deployed system should add (i) frequent re-training or online fine-tuning, (ii) a drift detector that blends in or switches to a lag-dominated linear model when residuals grow, and (iii) adaptive prediction intervals.

### Limitations
1. **Perfect weather forecasts.** Future weather comes from the reanalysis, so the results are an upper bound on accuracy in operation. Because the ablation shows that weather contributes little, this bound is probably tight.
2. **Single split, single country.** One chronological split is used, without rolling-origin re-training. Hyper-parameters were set by hand rather than by a systematic search.
3. **Horizon mismatch with the operator.** The CND forecast is week-ahead, while ours is day-ahead.
4. **No re-training during the test year.** In practice, models would be re-fitted regularly, which would shrink the impact of the COVID-19 break considerably.
5. **One ablation seed.** Ablation variants were trained with a single seed. Differences below about 0.1 MAPE points (weather, the 336 h lookback) are within seed noise.

### Future work
Rolling-origin evaluation with periodic re-training; drift detection with automatic fallback or blending; adaptive conformal inference; probabilistic deep models (quantile loss, DeepAR); the Temporal Fusion Transformer and N-BEATS/N-HiTS; decoder designs that also see recent load; and numerical weather *forecasts* instead of reanalysis.

### Conclusion
We built a complete, reproducible deep-learning pipeline for day-ahead electricity demand forecasting in Panama. It covers data cleaning, leakage-free splitting and scaling, six deep architectures trained with three seeds each, strong classical baselines, the official operator forecast, Diebold–Mariano tests, ablations and conformal uncertainty. Under stable conditions, deep sequence models are the most accurate method, at 2.8–2.9% MAPE, roughly 18% below the best classical model and 44% below the operator. Their reliance on learned calendar-driven load profiles makes them fragile under a structural break such as the COVID-19 lockdown. In that period, a simple ridge model on lagged load is more robust and wins the full-year comparison. The main lesson is that accuracy on in-distribution data and robustness to regime change are different properties. A production forecaster needs both, which requires pairing deep models with drift monitoring, re-training and adaptive uncertainty.
""")

md(r"""
## 14. References
1. Aguilar Madrid, E., & Antonio, N. (2021). Short-term electricity load forecasting with machine learning. *Information*, 12(2), 50.
2. Aguilar Madrid, E. (2021). Short-term electricity load forecasting (Panama case study). Kaggle dataset / Mendeley Data.
3. Hong, T., & Fan, S. (2016). Probabilistic electric load forecasting: A tutorial review. *International Journal of Forecasting*, 32(3), 914–938.
4. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
5. Cho, K., et al. (2014). Learning phrase representations using RNN encoder–decoder for statistical machine translation. *EMNLP*.
6. Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to sequence learning with neural networks. *NeurIPS*.
7. Bai, S., Kolter, J. Z., & Koltun, V. (2018). An empirical evaluation of generic convolutional and recurrent networks for sequence modeling. *arXiv:1803.01271*.
8. Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS*.
9. Lim, B., Arık, S. Ö., Loeff, N., & Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. *International Journal of Forecasting*, 37(4), 1748–1764.
10. Zeng, A., Chen, M., Zhang, L., & Xu, Q. (2023). Are Transformers effective for time series forecasting? *AAAI*.
11. Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *KDD*.
12. Diebold, F. X., & Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
13. Harvey, D., Leybourne, S., & Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281–291.
14. Vovk, V., Gammerman, A., & Shafer, G. (2005). *Algorithmic Learning in a Random World*. Springer.
15. Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. *Foundations and Trends in Machine Learning*, 16(4), 494–591.
16. Gibbs, I., & Candès, E. (2021). Adaptive conformal inference under distribution shift. *NeurIPS*.
""")

md("## Appendix — export outputs & reproducibility")
code(r"""
pred_out = pd.DataFrame({"Actual": Y_TD.ravel(), **{k: v["td"].ravel() for k, v in ENS.items()}}, index=TS_TD)
pred_out.to_csv(OUT / "test_day_ahead_predictions.csv", index_label="datetime")
json.dump({"config": CFG, "best_dl": BEST_DL, "device": str(DEVICE),
           "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
           "torch": torch.__version__, "runtime_min": (time.time() - NOTEBOOK_START) / 60,
           "histories": {k: v for k, v in HISTS.items()}}, open(OUT / "run_info.json", "w"), indent=1, default=float)
archive = shutil.make_archive("panama_stlf_outputs", "zip", OUT)
print(f"Total notebook runtime: {(time.time() - NOTEBOOK_START)/60:.1f} min | archive: {archive}")
if SAVE_TO_DRIVE and IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    dst = Path("/content/drive/MyDrive/Panama_STLF"); dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(archive, dst); print("copied to", dst)
if IN_COLAB:
    from google.colab import files
    files.download(archive)
""")

# =========================================================================== #
nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
}
out = Path(__file__).resolve().parents[1] / "colab" / "Panama_STLF_Deep_Learning.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out, f"({len(C)} cells)")
