# Short-Term Electricity Load Forecasting for Panama with Deep Learning

Advanced Deep Learning (ADL) project · Dataset: [Short-term electricity load forecasting (Panama), Kaggle](https://www.kaggle.com/datasets/ernestojaguilar/shortterm-electricity-load-forecasting-panama)

The project is **one self-contained Google Colab notebook**, already executed on a T4 GPU with all outputs saved:

**[`colab/Panama_STLF_Deep_Learning.ipynb`](colab/Panama_STLF_Deep_Learning.ipynb)** (report, code, figures and results)

**Interactive dashboard (Streamlit):** <https://panama-load-forecasting.streamlit.app>. It shows model comparison by period, a week-by-week forecast explorer, monthly and hourly error, ablation, training curves, prediction intervals, significance tests and all report figures. The source is [`app.py`](app.py). To run it locally, use `pip install -r requirements.txt` and then `streamlit run app.py`.

All exported results from that run are in **[`results/`](results/)**: 17 figures, 5 tables (CSV + LaTeX), the day-ahead test predictions, and 18 trained model checkpoints.

## Headline results (test year Jul 2019 – Jun 2020, day-ahead MAPE)

| Model | Full test year | Pre-COVID (Jul 19 – mid-Mar 20) | COVID lockdown (mid-Mar – Jun 20) |
|---|---|---|---|
| **Ridge** (linear, 168 lags) | **4.06%** | 3.45% | 5.57% |
| XGBoost | 4.46% | 3.51% | 6.82% |
| TCN | 4.60% | 2.99% | 8.60% |
| MLP | 4.76% | 3.26% | 8.49% |
| DL ensemble (6 models) | 4.85% | **2.86%** | 9.78% |
| Transformer | 4.88% | 3.44% | 8.43% |
| Pre-dispatch forecast (CND, operator) | 5.20% | 5.06% | 5.54% |
| LSTM (seq2seq) | 5.33% | 2.91% | 11.33% |
| CNN-LSTM (selected on validation) | 5.41% | 2.91% | 11.62% |
| GRU (seq2seq) | 5.54% | **2.84%** | 12.25% |
| Seasonal naive (168 h) | 5.90% | 6.01% | 5.63% |

**Main findings**
1. **Under stable conditions, deep learning wins clearly.** The recurrent seq2seq models and the ensemble reach 2.8–2.9% MAPE. That is about 18% lower than the best classical model and about 44% lower than the operator's official forecast.
2. **Under the COVID-19 lockdown, the deep models break down** (8–12% MAPE). They over-predict the daytime peak, because they learned to rely on calendar-driven load profiles. Ridge, which follows recent load, stays robust and so wins over the full year.
3. **Ablation:** calendar features matter most (+1.0 MAPE points when removed), weather adds almost nothing (−0.04), and a one-week lookback is enough.
4. **Statistics:** the Diebold–Mariano test shows that the TCN, the DL ensemble, Ridge and XGBoost are significantly better than the CNN-LSTM over the full year. The CNN-LSTM is statistically on par with the operator.
5. **Uncertainty:** 90% split-conformal intervals cover 83% of hours before COVID but only 36% during the lockdown, because the exchangeability assumption no longer holds.

## How to re-run it in Google Colab

1. Open <https://colab.research.google.com>, choose **File → Upload notebook**, and select `colab/Panama_STLF_Deep_Learning.ipynb`.
2. Select **Runtime → Change runtime type → T4 GPU → Save**.
3. Select **Runtime → Run all**. The dataset is downloaded from Kaggle automatically. If that fails, upload `continuous dataset.csv` and `weekly pre-dispatch forecast.csv` (they are in `data/`).
4. The run takes **about 50 minutes** on a T4. At the end, `panama_stlf_outputs.zip` (figures, tables, checkpoints) is downloaded.

> If Colab says *"No backend with GPU available"*, the free GPU quota is used up or the GPUs are busy. Try again later. Keep the tab open during the run, because idle free sessions can disconnect.

## What the notebook contains

| Part | Content |
|---|---|
| **Task** | Day-ahead, direct multi-horizon forecasting: the last 168 h of load, weather and calendar data plus the known covariates of the next 24 h are used to predict the next 24 hourly loads |
| **Data** | 48,048 hourly records (Jan 2015 – Jun 2020): national demand, MERRA-2 weather for 3 cities, holiday and school flags, and the CND pre-dispatch forecast |
| **Cleaning** | Hourly grid, gap interpolation, and 16 blackout hours removed (e.g. the national outage of 20 Jan 2019) |
| **Split** | Chronological, with scaling statistics from the training period only. Train 2015–2018, validation H1 2019, test Jul 2019 – Jun 2020 |
| **Models** | Seasonal naive (24 h / 168 h), Ridge, XGBoost, MLP, Seq2Seq LSTM, Seq2Seq GRU, CNN-LSTM, TCN, Transformer, and a DL ensemble |
| **Training** | AdamW, ReduceLROnPlateau, early stopping, gradient clipping, 3 seeds per deep model, about 35k training windows |
| **Evaluation** | MAPE / MAE / RMSE / R²; pre-COVID vs COVID; error by horizon, hour, month and holiday |
| **Statistics** | Diebold–Mariano test with the Harvey–Leybourne–Newbold correction |
| **Uncertainty** | Split conformal prediction intervals (80 / 90 / 95%) |
| **Ablation** | Without weather, without calendar features, load only, lookback 48 h vs 168 h vs 336 h |
| **Write-up** | Abstract, introduction, research questions, method with equations, results, discussion, limitations, future work, conclusion and 16 references |

## Folder layout

```
ADL Project/
├── colab/Panama_STLF_Deep_Learning.ipynb   ← the project (executed, with outputs)
├── app.py, requirements.txt                ← Streamlit dashboard (deployed on Streamlit Cloud)
├── results/                                ← exported outputs of the GPU run
│   ├── figures/        17 PNG figures (fig01 … fig14)
│   ├── tables/         table1 … table5 (.csv and .tex for LaTeX reports)
│   ├── checkpoints/    trained weights, 6 models × 3 seeds (.pt)
│   ├── test_day_ahead_predictions.csv
│   ├── key_findings.md
│   └── run_info.json   config, training histories, runtime
├── data/                                   ← dataset from Kaggle
├── tools/build_colab_notebook.py           ← generates the notebook source
└── README.md
```
