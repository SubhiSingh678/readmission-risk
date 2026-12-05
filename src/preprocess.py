import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DROP_COLS = ["weight", "payer_code", "examide", "citoglipton", "encounter_id"]
EXPIRED_HOSPICE = [11, 13, 14, 19, 20, 21]
MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]  # examide / citoglipton already excluded


def load_raw(path: str) -> pd.DataFrame:
    # keep_default_na=False so the string "None" in lab columns is NOT turned into NaN
    return pd.read_csv(path, na_values="?", keep_default_na=False, low_memory=False)


def icd9_group(code) -> str:
    if pd.isna(code) or code == "":
        return "Missing"
    s = str(code)
    if s[0] in ("V", "E"):
        return "Other"
    try:
        v = float(s)
    except ValueError:
        return "Other"
    if 250 <= v < 251: return "Diabetes"
    if 390 <= v < 460 or v == 785: return "Circulatory"
    if 460 <= v < 520 or v == 786: return "Respiratory"
    if 520 <= v < 580 or v == 787: return "Digestive"
    if 580 <= v < 630 or v == 788: return "Genitourinary"
    if 710 <= v < 740: return "Musculoskeletal"
    if 800 <= v < 1000: return "Injury"
    if 140 <= v < 240: return "Neoplasms"
    return "Other"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # remove rows where readmission is impossible / invalid
    df = df[~df["discharge_disposition_id"].isin(EXPIRED_HOSPICE)]
    df = df[df["gender"] != "Unknown/Invalid"]

    # target
    df["target"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"] + DROP_COLS)

    # missing-value handling
    df["race"] = df["race"].fillna("Unknown")
    for col in ["max_glu_serum", "A1Cresult"]:
        df[col] = df[col].replace("None", "NotMeasured").fillna("NotMeasured")

    spec = df["medical_specialty"].fillna("Unknown")
    top = spec.value_counts().head(10).index
    df["medical_specialty"] = spec.where(spec.isin(top), "Other")

    # age bucket -> numeric midpoint, e.g. "[70-80)" -> 75
    df["age"] = df["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(int).mean(axis=1)

    # diagnosis codes -> clinical groups
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c] = df[c].map(icd9_group)

    # ID columns are categories, not numbers
    for c in ["admission_type_id", "admission_source_id", "discharge_disposition_id"]:
        df[c] = df[c].astype(str)

    # pharmacy features
    df["n_meds_active"] = (df[MED_COLS] != "No").sum(axis=1)
    df["n_meds_changed"] = df[MED_COLS].isin(["Up", "Down"]).sum(axis=1)

    return df.reset_index(drop=True)


def split_by_patient(df: pd.DataFrame, test_size=0.2, seed=42):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, df["target"], groups=df["patient_nbr"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level transforms shared by training and the API."""
    df = df.copy()
    df["age"] = df["age"].str.extract(r"\[(\d+)-(\d+)\)").astype(int).mean(axis=1)
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c] = df[c].map(icd9_group)
    for c in ["admission_type_id", "admission_source_id", "discharge_disposition_id"]:
        df[c] = df[c].astype(str)
    df["n_meds_active"] = (df[MED_COLS] != "No").sum(axis=1)
    df["n_meds_changed"] = df[MED_COLS].isin(["Up", "Down"]).sum(axis=1)
    return df