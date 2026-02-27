import os
import pandas as pd

RAW_PATH = os.path.join("data", "raw", "Churn Prediction DataSet.csv")
OUT_PATH = os.path.join("data", "processed", "raw_loaded.csv")

def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    if not os.path.exists(RAW_PATH):
        raise FileNotFoundError(f"Raw dataset not found at: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)
    df.columns = [c.strip() for c in df.columns]

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df.to_csv(OUT_PATH, index=False)
    print(f"[OK] Saved loaded raw data -> {OUT_PATH} | shape={df.shape}")

if __name__ == "__main__":
    main()