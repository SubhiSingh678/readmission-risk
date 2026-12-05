from contextlib import asynccontextmanager
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.preprocess import MED_COLS, engineer_features

DrugStatus = Literal["No", "Steady", "Up", "Down"]
AGE_BUCKETS = Literal[
    "[0-10)", "[10-20)", "[20-30)", "[30-40)", "[40-50)",
    "[50-60)", "[60-70)", "[70-80)", "[80-90)", "[90-100)",
]

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["bundle"] = joblib.load("models/readmission.joblib")
    yield


app = FastAPI(title="Readmission Risk API", version="1.0.0", lifespan=lifespan)


class Patient(BaseModel):
    race: str = "Unknown"
    gender: Literal["Male", "Female"]
    age: AGE_BUCKETS
    admission_type_id: int = Field(ge=1, le=8)
    discharge_disposition_id: int = Field(ge=1, le=30)
    admission_source_id: int = Field(ge=1, le=26)
    time_in_hospital: int = Field(ge=1, le=14)
    medical_specialty: str = "Unknown"
    num_lab_procedures: int = Field(ge=0, le=150)
    num_procedures: int = Field(ge=0, le=10)
    num_medications: int = Field(ge=0, le=100)
    number_outpatient: int = Field(ge=0, le=50)
    number_emergency: int = Field(ge=0, le=50)
    number_inpatient: int = Field(ge=0, le=30)
    diag_1: Optional[str] = None
    diag_2: Optional[str] = None
    diag_3: Optional[str] = None
    number_diagnoses: int = Field(ge=1, le=16)
    max_glu_serum: Literal["NotMeasured", "Norm", ">200", ">300"] = "NotMeasured"
    A1Cresult: Literal["NotMeasured", "Norm", ">7", ">8"] = "NotMeasured"
    change: Literal["No", "Ch"]
    diabetesMed: Literal["Yes", "No"]
    # drugs: any omitted drug defaults to "No"
    drugs: dict[str, DrugStatus] = Field(default_factory=dict)


class Prediction(BaseModel):
    readmission_probability: float
    flagged_high_risk: bool
    threshold: float
    disclaimer: str


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "bundle" in state}


@app.post("/predict", response_model=Prediction)
def predict(p: Patient):
    b = state["bundle"]
    row = p.model_dump(exclude={"drugs"})
    for d in MED_COLS:
        row[d] = p.drugs.get(d, "No")
    df = engineer_features(pd.DataFrame([row]))[b["features"]]

    raw = b["model"].predict_proba(df)[:, 1]
    prob = float(b["calibrator"].predict(raw)[0])
    return Prediction(
        readmission_probability=round(prob, 4),
        flagged_high_risk=prob >= b["threshold"],
        threshold=round(b["threshold"], 4),
        disclaimer="Decision-support demo trained on 1999-2008 US hospital data. "
                   "Not medical advice.",
    )