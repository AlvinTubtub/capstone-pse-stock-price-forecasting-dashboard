# ForecastPH — Streamlit Edition

A Streamlit rewrite of the ForecastPH stock forecasting dashboard, with one key
difference: **the predictions are real**. Upload an OHLCV CSV and the app
trains three models on it from scratch — no mock/random data.

## Models
- **Lag-Informed Regression** — `scikit-learn` linear regression on lagged closes, moving averages, and momentum features.
- **ARIMA** — `statsmodels` ARIMA(5,1,0) with walk-forward validation on the test split.
- **LSTM** — a small `TensorFlow/Keras` recurrent network trained on a scaled sliding window of closes.

All three are trained on a **chronological 70/15/15 train/validation/test split**
(no shuffling, so no data leakage) and scored with **RMSE, MAE, MAPE, and R²**
against a naive "tomorrow = today" baseline.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # on Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## CSV format

Your CSV needs these columns (case-insensitive, order doesn't matter):

| Date (optional) | Open | High | Low | Close | Volume |
|---|---|---|---|---|---|
| 2026-01-02 | 100.0 | 101.5 | 99.8 | 101.2 | 523000 |

A **Download template CSV** button on the "Upload & Predict" page gives you a
starter file with the exact expected headers. If you omit `Date`, the app
auto-generates a business-day index.

You need at least ~40 rows for a meaningful train/validation/test split —
realistically, 100+ rows (about 5 months of trading days) will give much more
stable ARIMA/LSTM results than a handful of rows.

## Project structure

```
pse_app/
├── app.py            # Streamlit UI: pages, charts, upload flow
├── forecasting.py     # Model training, evaluation, next-day prediction logic
├── requirements.txt
└── README.md
```

## Notes on fidelity to the original dashboard

- Kept: page structure (Home / Upload & Predict / Model Performance / Learn / About),
  RMSE-MAE bar chart, predicted-vs-actual view, metric explainer cards, and both
  disclaimer banners.
- Changed: the original HTML/JS demo used `Math.random()` to fabricate both the
  historical OHLCV data and the "predictions." This version trains real models on
  whatever data you upload, so results will vary by dataset and won't always look
  as polished as a scripted demo — that's expected of real time-series forecasting
  on financial data.
- Not ported: the built-in list of 15 PSE-listed companies with pre-baked mock
  metrics, and the company browsing/comparison pages — since those existed only to
  showcase fake data. If you want that back (e.g. to let users pick a company
  instead of uploading a file), you'd feed each company's *real* historical CSV
  into the same `forecasting.py` functions.

## Limitations to know about

- LSTM needs a reasonable amount of data and epochs to train well; on very small
  or very short CSVs its test-set R² can come out negative (i.e. worse than
  guessing the mean) — the app will still show this honestly rather than hide it.
- ARIMA here uses a fixed order (5,1,0) rather than auto-tuned (p,d,q); for a
  capstone project you may want to swap in `pmdarima.auto_arima` for automatic
  order selection.
- This is an educational tool. Do not use its output for real trading decisions.
