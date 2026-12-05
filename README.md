# 30-Day Hospital Readmission Risk API

An end-to-end ML project: data cleaning, model training, evaluation, a validated prediction API, tests, and a Docker deployment.

**Live demo:** https://YOUR-SERVICE-URL.onrender.com/docs
*(Free hosting: the first request after inactivity can take about a minute to wake up.)*

## Problem

Predict whether a diabetic patient will be readmitted to hospital within 30 days of discharge, using the UCI *Diabetes 130-US Hospitals (1999-2008)* dataset (about 100k encounters). The output is a calibrated risk probability and a high-risk flag, intended as a screening aid for follow-up (for example a pharmacist call), not a diagnosis.

## Data cleaning decisions

- Dropped `weight` (97% missing), `payer_code`, and constant columns.
- Treated "None" in `A1Cresult` and `max_glu_serum` as a real category ("not measured"), not as missing.
- Removed encounters ending in death or hospice, since readmission is impossible.
- Grouped hundreds of ICD-9 diagnosis codes into 9 clinical categories.
- Engineered pharmacy features: number of active diabetes drugs and number of drugs whose dose changed.
- **Split by patient, not by row.** 71,518 patients appear in 101,766 encounters, so a row-level split would leak the same patient into train and test.

## Results (held-out test set, 19,773 encounters)

| Model | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Random baseline | n/a | 0.500 | 0.114 |
| Logistic regression | 0.211 | 0.671 | 0.226 |
| **LightGBM (chosen)** | 0.225 | 0.681 | 0.243 |

Only 11.4% of encounters are positive, so accuracy is misleading and PR-AUC is the headline metric. LightGBM beats logistic regression by a small margin, which shows most of the signal is simple utilisation history.

**Calibration.** Class weighting makes raw scores overstate risk, so I applied isotonic calibration fitted on out-of-fold training predictions. Brier score improved from 0.209 to 0.095 (see `reports/calibration.png`).

**Operating point.** The threshold (0.1109) was chosen on training data to reach about 60% recall, then evaluated once on the test set:

| Recall | Precision | Flag rate | Missed | Caught |
|---|---|---|---|---|
| 0.62 | 0.18 | 39% | 856 | 1,388 |

Flagged patients are readmitted at about 1.6x the base rate. To catch about 60% of readmissions, roughly 4 in 10 patients are flagged, so this is only useful where follow-up is cheap.

**What drives predictions** (permutation importance, `reports/importance.png`): prior inpatient visits (`number_inpatient`) and discharge destination dominate. Medication features added little beyond utilisation history.

## API

- `GET /health`
- `POST /predict` — validated input (Pydantic), returns calibrated probability, flag, threshold, and a disclaimer.

## Tech

pandas, scikit-learn (Pipeline and ColumnTransformer), LightGBM, FastAPI, Pydantic, pytest, Docker, Render.

## Run locally

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python -m src.train       # compare models
python -m src.evaluate    # calibrate, choose threshold, save model
pytest -q
uvicorn api.main:app --reload
```

(Download `diabetic_data.csv` from UCI into `data/raw/`.)

## Limitations

- Data is from 1999-2008 US hospitals and may not reflect current practice or other populations.
- Modest discrimination (ROC-AUC 0.68): useful for risk stratification, not individual prediction.
- Not externally validated or clinically tested. Not medical advice.