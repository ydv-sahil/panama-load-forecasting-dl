
### Key findings (generated from this run)

* **RQ1 - deep learning vs baselines.** The best model overall on the test year is **Ridge** (MAPE 4.06%).
  The selected deep model, **CNN-LSTM** (chosen on validation), reaches **5.41%** MAPE / 63.4 MW MAE,
  compared with 4.46% for XGBoost, 5.90% for the weekly seasonal-naive forecast and **5.20%** for the operator's week-ahead pre-dispatch forecast.
  Relative to the seasonal-naive forecast this is a 8% error reduction.
* **RQ2 - architectures.** Ranking of the deep models by test MAPE: TCN (4.60%), MLP (4.76%), Transformer (4.88%), LSTM (5.33%), CNN-LSTM (5.41%), GRU (5.54%).
  The DL ensemble scores 4.85%. Diebold-Mariano, XGBoost vs CNN-LSTM: statistic -4.15, p = 3.3e-05 (better than ref).
* **RQ3 - inputs.** Removing weather changes the test MAPE by -0.04 points, and removing calendar features by +1.01 points
  (lookback 48 h: +0.12, lookback 336 h: -0.02).
* **RQ4 - robustness.** For CNN-LSTM, MAPE rises from 2.91% before the lockdown to 11.62% during it.
  The 90% conformal interval (mean width 125 MW) covers 83.2% of hours pre-COVID and 35.9% during COVID.
