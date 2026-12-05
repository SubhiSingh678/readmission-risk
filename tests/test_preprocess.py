import pandas as pd
from src.preprocess import icd9_group, engineer_features, MED_COLS


def test_icd9_groups():
    assert icd9_group("250.01") == "Diabetes"
    assert icd9_group("428") == "Circulatory"
    assert icd9_group("486") == "Respiratory"
    assert icd9_group("V57") == "Other"
    assert icd9_group(None) == "Missing"


def _row(**over):
    row = {
        "age": "[70-80)", "diag_1": "428", "diag_2": "250.01", "diag_3": "414",
        "admission_type_id": 1, "admission_source_id": 7,
        "discharge_disposition_id": 1,
    }
    row.update({d: "No" for d in MED_COLS})
    row.update(over)
    return pd.DataFrame([row])


def test_age_midpoint():
    assert engineer_features(_row())["age"].iloc[0] == 75


def test_med_counts():
    df = engineer_features(_row(insulin="Up", metformin="Steady"))
    assert df["n_meds_active"].iloc[0] == 2
    assert df["n_meds_changed"].iloc[0] == 1