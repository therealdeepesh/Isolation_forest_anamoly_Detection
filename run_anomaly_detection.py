import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# Path to dataset
CSV_PATH = "transactions_dataset.csv"

def main():
    # Load dataset
    print("📂 Loading dataset...")
    df = pd.read_csv(CSV_PATH, parse_dates=["transactionDate"])
    print(f"✅ Loaded {len(df)} transactions.")

    # --- Feature engineering ---
    # Expected total = qty * unit price
    df["expectedTotal"] = (df["quantity"] * df["pricePerUnit"]).round(2)
    df["expectedTotal_safe"] = df["expectedTotal"].replace({0: 1e-6})

    # Ratio between actual and expected
    df["price_ratio"] = (
        df["totalAmount"] / df["expectedTotal_safe"]
    ).replace([float("inf"), float("-inf")], pd.NA).fillna(0)

    # Date features
    df["dayOfWeek"] = pd.to_datetime(df["transactionDate"]).dt.dayofweek

    # Encode categorical variables safely
    df["transactionType_code"] = df["transactionType"].astype("category").cat.codes
    df["market_code"] = df["marketName"].astype("category").cat.codes

    # Feature set
    features = [
        "quantity",
        "pricePerUnit",
        "price_ratio",
        "transactionType_code",
        "market_code",
        "dayOfWeek",
    ]
    X = df[features].fillna(0).astype(float).values

    # --- Feature scaling ---
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # --- Train Isolation Forest ---
    print("🌲 Training Isolation Forest...")
    clf = IsolationForest(
        n_estimators=300,      # more trees → more stable
        contamination=0.03,    # 3% of data expected to be anomalies (tune this!)
        random_state=42,
        bootstrap=True         # more robust to sampling
    )
    clf.fit(X_scaled)

    # Predict anomalies
    df["iforest_label"] = clf.predict(X_scaled)  # -1 = anomaly, 1 = normal
    df["is_anomaly"] = df["iforest_label"] == -1
    df["anomaly_score"] = clf.decision_function(X_scaled)  # lower = more suspicious

    # Save results
    output_path = "transactions_with_anomalies.csv"
    df.to_csv(output_path, index=False)
    print(f"💾 Anomaly detection complete. Results saved to {output_path}.")
    print("📊 Anomaly counts:")
    print(df["is_anomaly"].value_counts())

    # Show top suspicious transactions
    print("\n⚠️ Top 10 most suspicious transactions:")
    print(df.sort_values("anomaly_score").head(10)[
        ["transactionDate", "quantity", "pricePerUnit", "totalAmount", 
         "transactionType", "marketName", "is_anomaly", "anomaly_score"]
    ])

if __name__ == "__main__":
    main()
