import os
import json
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

X_TEST_PATH  = os.path.join("data", "processed", "X_test.csv")
Y_TEST_PATH  = os.path.join("data", "processed", "y_test.csv")
MODEL_PATH   = os.path.join("models", "best_model.joblib")
OUT_PATH     = os.path.join("reports", "metrics.json")

def main():
    os.makedirs("reports", exist_ok=True)

    for p in [X_TEST_PATH, Y_TEST_PATH, MODEL_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}")

    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")

    model = joblib.load(MODEL_PATH)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
    }

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[OK] Saved -> {OUT_PATH}")
    print(metrics)

if __name__ == "__main__":
    main()