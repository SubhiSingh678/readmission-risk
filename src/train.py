import sys
import joblib
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import roc_auc_score, average_precision_score
from lightgbm import LGBMClassifier

from src.preprocess import load_raw, clean, split_by_patient
from src.features import FEATURES, build_preprocessor


def get_models():
    return {
        "logreg": Pipeline([
            ("prep", build_preprocessor(scale_numeric=True)),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "lgbm": Pipeline([
            ("prep", build_preprocessor(scale_numeric=False)),
            ("clf", LGBMClassifier(
                n_estimators=400, learning_rate=0.03, num_leaves=31,
                min_child_samples=50, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, reg_lambda=1.0,
                class_weight="balanced", random_state=42, verbose=-1,
            )),
        ]),
    }


def main(data_path="data/raw/diabetic_data.csv"):
    df = clean(load_raw(data_path))
    train, test = split_by_patient(df)

    X_train, y_train, g_train = train[FEATURES], train["target"], train["patient_nbr"]
    X_test, y_test = test[FEATURES], test["target"]

    cv = GroupKFold(n_splits=5)
    results = {}
    for name, model in get_models().items():
        cv_auc = cross_val_score(model, X_train, y_train, groups=g_train,
                                 cv=cv, scoring="average_precision", n_jobs=-1)
        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        results[name] = {
            "cv_pr_auc": cv_auc.mean(),
            "test_roc_auc": roc_auc_score(y_test, proba),
            "test_pr_auc": average_precision_score(y_test, proba),
        }
        print(name, {k: round(v, 4) for k, v in results[name].items()})
        joblib.dump(model, f"models/{name}.joblib")

    print("baseline PR-AUC (random) =", round(y_test.mean(), 4))


if __name__ == "__main__":
    main()