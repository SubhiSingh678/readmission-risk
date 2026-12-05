from fastapi.testclient import TestClient
from api.main import app

PAYLOAD = {
    "gender": "Female", "age": "[70-80)",
    "admission_type_id": 1, "discharge_disposition_id": 1, "admission_source_id": 7,
    "time_in_hospital": 5, "num_lab_procedures": 45, "num_procedures": 1,
    "num_medications": 15, "number_outpatient": 0, "number_emergency": 1,
    "number_inpatient": 3, "diag_1": "428", "diag_2": "250.01", "diag_3": "414",
    "number_diagnoses": 8, "change": "Ch", "diabetesMed": "Yes",
    "drugs": {"insulin": "Up", "metformin": "Steady"},
}


def test_health():
    with TestClient(app) as c:  # context manager runs the lifespan (loads model)
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json()["model_loaded"] is True


def test_predict_valid():
    with TestClient(app) as c:
        r = c.post("/predict", json=PAYLOAD)
        assert r.status_code == 200
        body = r.json()
        assert 0 <= body["readmission_probability"] <= 1
        assert isinstance(body["flagged_high_risk"], bool)


def test_predict_rejects_bad_input():
    with TestClient(app) as c:
        bad = {**PAYLOAD, "age": "seventy"}
        assert c.post("/predict", json=bad).status_code == 422


def test_more_inpatient_visits_means_higher_risk():
    with TestClient(app) as c:
        lo = c.post("/predict", json={**PAYLOAD, "number_inpatient": 0}).json()
        hi = c.post("/predict", json={**PAYLOAD, "number_inpatient": 5}).json()
        assert hi["readmission_probability"] > lo["readmission_probability"]