# Liquidity Stress Prediction

Zindi challenge — predicting whether a mobile money customer will run into liquidity stress in the next 30 days, using 6 months of transaction history.

## Scores

| Metric | OOF |
|--------|-----|
| AUC | 0.907 |
| Log Loss | 0.250 |
| Blend (0.6×LL + 0.4×(1−AUC)) | 0.187 |

## Structure

```
├── config/config.py      paths, column names, model params
├── src/
│   ├── data.py           loading and cleaning
│   ├── features.py       feature engineering
│   ├── model.py          lgbm training with 5-fold CV
│   └── utils.py          build and save submission file
├── scripts/
│   └── run_pipeline.py   run everything end to end
├── notebooks/            exploration and scratch work
└── data/raw/             put Train.csv, Test.csv, SampleSubmission.csv here
```

## Setup

```bash
pip install -r requirements.txt
```

Drop the data files into `data/raw/`, then:

```bash
python scripts/run_pipeline.py
```

Submission lands in `outputs/submission.csv`.

## Features

Covers all 7 transaction types (`paybill`, `merchantpay`, `transfer_from_bank`, `mm_send`, `received`, `deposit`, `withdraw`) across m1–m6. For each type and sub-metric, the pipeline computes 6-month aggregates (total, mean, std, max), trend features (early vs recent 3-month delta, slope), and cross-type ratios (outflow/inflow, withdraw/deposit). Balance trajectory and spend diversity features are also included. 226 new features on top of 184 raw.

## Model

LightGBM, 5-fold stratified CV, early stopping at 75 rounds. Learning rate 0.03 with 1000 estimators — folds typically stop between 250–400 iterations.
