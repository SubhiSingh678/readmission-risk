import json
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, precision_recall_curve,
                             roc_auc_score)
from sklearn.model_selection import GroupKFold, cross_val_predict

from src.features import FEATURES
from src.preprocess import clean, load_raw, split_by_patient
from src.train import get_models

TARGET_RECALL = 0.60  # business choice: catch ~60% of readmissions
matplotlib.use("Agg")

def main(data_path="data/raw/diabetic_data.csv"):
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    df = clean(load_raw(data_path))
    train, test = split_by_patient(df)
    X_train, y_train, g_train = train[FEATURES], train["target"], train["patient_nbr"]
    X_test, y_test = test[FEATURES], test["target"]

    model = get_models()["lgbm"]

    # 1) out-of-fold predictions on TRAIN only -> used for calibration + threshold
    oof = cross_val_predict(model, X_train, y_train, groups=g_train,
                            cv=GroupKFold(n_splits=5),
                            method="predict_proba", n_jobs=-1)[:, 1]

    # 2) calibrate raw scores into real probabilities
    iso = IsotonicRegression(out_of_bounds="clip").fit(oof, y_train)
    oof_cal = iso.predict(oof)

    # 3) pick the highest threshold that still reaches the target recall
    prec, rec, thr = precision_recall_curve(y_train, oof_cal)
    ok = np.where(rec[:-1] >= TARGET_RECALL)[0]
    threshold = float(thr[ok[-1]])

    # 4) fit on full train, evaluate ONCE on test
    model.fit(X_train, y_train)
    test_raw = model.predict_proba(X_test)[:, 1]
    test_cal = iso.predict(test_raw)
    pred = (test_cal >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    metrics = {
        "threshold": round(threshold, 4),
        "roc_auc": round(roc_auc_score(y_test, test_cal), 4),
        "pr_auc": round(average_precision_score(y_test, test_cal), 4),
        "brier_raw": round(brier_score_loss(y_test, test_raw), 4),
        "brier_calibrated": round(brier_score_loss(y_test, test_cal), 4),
        "recall": round(tp / (tp + fn), 4),
        "precision": round(tp / (tp + fp), 4),
        "flag_rate": round(pred.mean(), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "baseline_pr_auc": round(y_test.mean(), 4),
    }
    print(json.dumps(metrics, indent=2))
    json.dump(metrics, open("reports/metrics.json", "w"), indent=2)

    # calibration plot: raw vs calibrated
    plt.figure(figsize=(5, 5))
    for label, p in [("raw", test_raw), ("calibrated", test_cal)]:
        frac, mean_p = calibration_curve(y_test, p, n_bins=10, strategy="quantile")
        plt.plot(mean_p, frac, marker="o", label=label)
    plt.plot([0, 1], [0, 1], "k--", label="perfect")
    plt.xlabel("Predicted probability"); plt.ylabel("Observed rate")
    plt.legend(); plt.tight_layout(); plt.savefig("reports/calibration.png", dpi=150)
    plt.close()

    # permutation importance on ORIGINAL columns
    imp = permutation_importance(model, X_test, y_test, scoring="average_precision",
                                 n_repeats=5, random_state=42, n_jobs=-1)
    order = np.argsort(imp.importances_mean)[::-1][:15]
    plt.figure(figsize=(7, 5))
    plt.barh([FEATURES[i] for i in order][::-1], imp.importances_mean[order][::-1])
    plt.xlabel("Drop in PR-AUC when shuffled"); plt.tight_layout()
    plt.savefig("reports/importance.png", dpi=150)
    plt.close()
    for i in order[:10]:
        print(f"{FEATURES[i]:28s} {imp.importances_mean[i]:.4f}")

    # 5) ship everything the API needs in one file
    joblib.dump({"model": model, "calibrator": iso, "threshold": threshold,
                 "features": FEATURES}, "models/readmission.joblib")


if __name__ == "__main__":
    main()