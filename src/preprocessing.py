import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

IN_PATH = os.path.join("data", "processed", "raw_loaded.csv")

X_TRAIN_PATH = os.path.join("data", "processed", "X_train.csv")
X_TEST_PATH  = os.path.join("data", "processed", "X_test.csv")
Y_TRAIN_PATH = os.path.join("data", "processed", "y_train.csv")
Y_TEST_PATH  = os.path.join("data", "processed", "y_test.csv")

REPORT_PATH = os.path.join("reports", "data_validation.json")

TARGET_COL = "Churn"
RANDOM_STATE = 42

def main():
    os.makedirs("reports", exist_ok=True)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)

    if not os.path.exists(IN_PATH):
        raise FileNotFoundError(f"Input not found. Run ingestion first: {IN_PATH}")

    df = pd.read_csv(IN_PATH)
    df.columns = [c.strip() for c in df.columns]

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found. Columns: {list(df.columns)}")

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df[TARGET_COL] = df[TARGET_COL].astype(str).str.strip().str.lower()
    df = df[df[TARGET_COL].isin(["yes", "no"])].copy()
    df[TARGET_COL] = df[TARGET_COL].map({"yes": 1, "no": 0})

    for col in df.columns:
        if col == TARGET_COL:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            mode_val = df[col].mode(dropna=True)
            df[col] = df[col].fillna(mode_val.iloc[0] if len(mode_val) else "Unknown")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)
    y_train.to_csv(Y_TRAIN_PATH, index=False, header=True)
    y_test.to_csv(Y_TEST_PATH, index=False, header=True)

    validation_report = {
        "rows_total": int(df.shape[0]),
        "cols_total": int(df.shape[1]),
        "train_rows": int(X_train.shape[0]),
        "test_rows": int(X_test.shape[0]),
        "target_distribution_total": {
            "0_no": int((y == 0).sum()),
            "1_yes": int((y == 1).sum()),
        },
        "columns": list(df.columns),
        "notes": "TotalCharges coerced numeric; blanks->NaN->median; target yes/no->1/0."
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(validation_report, f, indent=2)

    print("[OK] Preprocessing complete")
    print(f"[OK] Saved train/test CSVs to data/processed/")
    print(f"[OK] Validation report -> {REPORT_PATH}")

if __name__ == "__main__":
    main()