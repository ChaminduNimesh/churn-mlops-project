import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, RocCurveDisplay
)

X_TRAIN_PATH = os.path.join("data", "processed", "X_train.csv")
Y_TRAIN_PATH = os.path.join("data", "processed", "y_train.csv")
X_TEST_PATH  = os.path.join("data", "processed", "X_test.csv")
Y_TEST_PATH  = os.path.join("data", "processed", "y_test.csv")

BEST_MODEL_PATH = os.path.join("models", "best_model.joblib")
BEST_MODEL_META = os.path.join("models", "best_model_meta.json")

EXPERIMENT_NAME = "Churn_Model_Comparison"
RANDOM_STATE = 42

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols)
        ]
    )

def plot_confusion(cm, out_path: str, title: str):
    fig = plt.figure()
    plt.imshow(cm)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def evaluate_run(y_true, y_pred, y_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)
    os.makedirs("ml_artifacts", exist_ok=True)

    for p in [X_TRAIN_PATH, Y_TRAIN_PATH, X_TEST_PATH, Y_TEST_PATH]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing: {p}. Run preprocessing first.")

    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH).squeeze("columns")
    X_test  = pd.read_csv(X_TEST_PATH)
    y_test  = pd.read_csv(Y_TEST_PATH).squeeze("columns")

    preprocessor = build_preprocessor(X_train)

    models = [
        ("LogisticRegression", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ("RandomForest", RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
    ]

    try:
        from xgboost import XGBClassifier
        models.append(("XGBoost", XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE
        )))
    except Exception:
        models.append(("GradientBoosting", GradientBoostingClassifier(random_state=RANDOM_STATE)))

    mlflow.set_experiment(EXPERIMENT_NAME)

    best_name, best_auc, best_pipeline, best_metrics = None, -1.0, None, None

    for name, clf in models:
        with mlflow.start_run(run_name=name):
            pipe = Pipeline(steps=[
                ("preprocess", preprocessor),
                ("model", clf)
            ])

            mlflow.log_param("model_name", name)

            pipe.fit(X_train, y_train)

            y_prob = pipe.predict_proba(X_test)[:, 1]
            y_pred = (y_prob >= 0.5).astype(int)

            metrics = evaluate_run(y_test, y_pred, y_prob)
            for k, v in metrics.items():
                mlflow.log_metric(k, v)

            cm = confusion_matrix(y_test, y_pred)
            cm_path = os.path.join("ml_artifacts", f"{name}_confusion_matrix.png")
            plot_confusion(cm, cm_path, f"{name} Confusion Matrix")
            mlflow.log_artifact(cm_path, artifact_path="plots")

            roc_path = os.path.join("ml_artifacts", f"{name}_roc_curve.png")
            fig = plt.figure()
            RocCurveDisplay.from_predictions(y_test, y_prob)
            plt.title(f"{name} ROC Curve")
            plt.tight_layout()
            fig.savefig(roc_path, dpi=150)
            plt.close(fig)
            mlflow.log_artifact(roc_path, artifact_path="plots")

            mlflow.sklearn.log_model(pipe, artifact_path="model")

            print(f"[{name}] metrics: {metrics}")

            if metrics["roc_auc"] > best_auc:
                best_auc = metrics["roc_auc"]
                best_name = name
                best_pipeline = pipe
                best_metrics = metrics

    joblib.dump(best_pipeline, BEST_MODEL_PATH)

    meta = {"best_model": best_name, "best_roc_auc": best_auc, "metrics": best_metrics}
    with open(BEST_MODEL_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[OK] Best model = {best_name} | ROC-AUC={best_auc:.4f}")
    print(f"[OK] Saved -> {BEST_MODEL_PATH}")
    print(f"[OK] Metadata -> {BEST_MODEL_META}")

if __name__ == "__main__":
    main()