from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import io
import os
from datetime import datetime

app = FastAPI(
    title="Anomaly Detection API",
    description="API for detecting anomalies in transaction data using Isolation Forest",
    version="1.0.0"
)

# Global variables to store model and scaler
model = None
scaler = None
feature_columns = [
    "quantity",
    "pricePerUnit", 
    "price_ratio",
    "transactionType_code",
    "market_code",
    "dayOfWeek"
]

class TransactionInput(BaseModel):
    transactionDate: str
    quantity: float
    pricePerUnit: float
    totalAmount: float
    transactionType: str
    marketName: str

class TransactionBatch(BaseModel):
    transactions: List[TransactionInput]

class AnomalyResult(BaseModel):
    is_anomaly: bool
    anomaly_score: float
    confidence: str

class BatchAnomalyResult(BaseModel):
    results: List[dict]
    summary: dict

def preprocess_transaction(transaction_data: pd.DataFrame) -> np.ndarray:
    """Preprocess transaction data for anomaly detection"""
    # Create a copy to avoid modifying original
    df = transaction_data.copy()
    
    # Parse date
    df["transactionDate"] = pd.to_datetime(df["transactionDate"])
    
    # Feature engineering (same as training)
    df["expectedTotal"] = (df["quantity"] * df["pricePerUnit"]).round(2)
    df["expectedTotal_safe"] = df["expectedTotal"].replace({0: 1e-6})
    
    # Price ratio
    df["price_ratio"] = (
        df["totalAmount"] / df["expectedTotal_safe"]
    ).replace([float("inf"), float("-inf")], pd.NA).fillna(0)
    
    # Date features
    df["dayOfWeek"] = df["transactionDate"].dt.dayofweek
    
    # Encode categorical variables (using simple label encoding for new data)
    # Note: In production, you'd want to save the encoders from training
    df["transactionType_code"] = df["transactionType"].astype("category").cat.codes
    df["market_code"] = df["marketName"].astype("category").cat.codes
    
    # Extract features
    X = df[feature_columns].fillna(0).astype(float).values
    
    return X

def load_model():
    """Load the trained model and scaler"""
    global model, scaler
    
    if os.path.exists("isolation_forest_model.pkl"):
        model = joblib.load("isolation_forest_model.pkl")
        scaler = joblib.load("scaler.pkl") if os.path.exists("scaler.pkl") else None
        return True
    return False

def train_and_save_model():
    """Train model if not exists"""
    global model, scaler
    
    try:
        # Load training data
        df = pd.read_csv("transactions_dataset.csv", parse_dates=["transactionDate"])
        
        # Feature engineering
        df["expectedTotal"] = (df["quantity"] * df["pricePerUnit"]).round(2)
        df["expectedTotal_safe"] = df["expectedTotal"].replace({0: 1e-6})
        df["price_ratio"] = (
            df["totalAmount"] / df["expectedTotal_safe"]
        ).replace([float("inf"), float("-inf")], pd.NA).fillna(0)
        df["dayOfWeek"] = pd.to_datetime(df["transactionDate"]).dt.dayofweek
        df["transactionType_code"] = df["transactionType"].astype("category").cat.codes
        df["market_code"] = df["marketName"].astype("category").cat.codes
        
        # Prepare features
        X = df[feature_columns].fillna(0).astype(float).values
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model
        model = IsolationForest(
            n_estimators=300,
            contamination=0.03,
            random_state=42,
            bootstrap=True
        )
        model.fit(X_scaled)
        
        # Save model and scaler
        joblib.dump(model, "isolation_forest_model.pkl")
        joblib.dump(scaler, "scaler.pkl")
        
        return True
    except Exception as e:
        print(f"Error training model: {e}")
        return False

@app.on_event("startup")
async def startup_event():
    """Initialize model on startup"""
    if not load_model():
        print("Model not found, training new model...")
        if not train_and_save_model():
            print("Failed to train model!")
        else:
            print("Model trained and saved successfully!")
    else:
        print("Model loaded successfully!")

@app.get("/")
async def root():
    """Health check endpoint"""
    return {"message": "Anomaly Detection API is running!", "status": "healthy"}

@app.get("/health")
async def health_check():
    """Detailed health check"""
    model_status = "loaded" if model is not None else "not loaded"
    scaler_status = "loaded" if scaler is not None else "not loaded"
    
    return {
        "status": "healthy",
        "model_status": model_status,
        "scaler_status": scaler_status,
        "timestamp": datetime.now().isoformat()
    }

@app.post("/predict/single", response_model=AnomalyResult)
async def predict_single_transaction(transaction: TransactionInput):
    """Predict anomaly for a single transaction"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([transaction.dict()])
        
        # Preprocess
        X = preprocess_transaction(df)
        
        # Scale if scaler is available
        if scaler is not None:
            X_scaled = scaler.transform(X)
        else:
            X_scaled = X
        
        # Predict
        prediction = model.predict(X_scaled)[0]
        anomaly_score = model.decision_function(X_scaled)[0]
        
        # Determine confidence level
        abs_score = abs(anomaly_score)
        if abs_score > 0.5:
            confidence = "high"
        elif abs_score > 0.2:
            confidence = "medium"
        else:
            confidence = "low"
        
        return AnomalyResult(
            is_anomaly=prediction == -1,
            anomaly_score=float(anomaly_score),
            confidence=confidence
        )
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing transaction: {str(e)}")

@app.post("/predict/batch", response_model=BatchAnomalyResult)
async def predict_batch_transactions(batch: TransactionBatch):
    """Predict anomalies for multiple transactions"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        # Convert to DataFrame
        df = pd.DataFrame([t.dict() for t in batch.transactions])
        
        # Preprocess
        X = preprocess_transaction(df)
        
        # Scale if scaler is available
        if scaler is not None:
            X_scaled = scaler.transform(X)
        else:
            X_scaled = X
        
        # Predict
        predictions = model.predict(X_scaled)
        anomaly_scores = model.decision_function(X_scaled)
        
        # Prepare results
        results = []
        anomaly_count = 0
        
        for i, (transaction, pred, score) in enumerate(zip(batch.transactions, predictions, anomaly_scores)):
            is_anomaly = pred == -1
            if is_anomaly:
                anomaly_count += 1
            
            abs_score = abs(score)
            if abs_score > 0.5:
                confidence = "high"
            elif abs_score > 0.2:
                confidence = "medium"
            else:
                confidence = "low"
            
            results.append({
                "transaction_index": i,
                "transaction_data": transaction.dict(),
                "is_anomaly": is_anomaly,
                "anomaly_score": float(score),
                "confidence": confidence
            })
        
        summary = {
            "total_transactions": len(batch.transactions),
            "anomalies_detected": anomaly_count,
            "anomaly_percentage": (anomaly_count / len(batch.transactions)) * 100
        }
        
        return BatchAnomalyResult(results=results, summary=summary)
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing batch: {str(e)}")

@app.post("/predict/csv")
async def predict_csv_file(file: UploadFile = File(...)):
    """Upload CSV file and get anomaly predictions"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Validate file type
    if not file.filename.endswith('.csv'):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    
    try:
        # Read CSV
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode('utf-8')))
        
        # Validate required columns
        required_columns = ["transactionDate", "quantity", "pricePerUnit", "totalAmount", "transactionType", "marketName"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise HTTPException(status_code=400, detail=f"Missing required columns: {missing_columns}")
        
        # Preprocess
        X = preprocess_transaction(df)
        
        # Scale if scaler is available
        if scaler is not None:
            X_scaled = scaler.transform(X)
        else:
            X_scaled = X
        
        # Predict
        predictions = model.predict(X_scaled)
        anomaly_scores = model.decision_function(X_scaled)
        
        # Add results to dataframe
        df["is_anomaly"] = predictions == -1
        df["anomaly_score"] = anomaly_scores
        
        # Save results
        output_filename = f"anomaly_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(output_filename, index=False)
        
        # Summary statistics
        anomaly_count = sum(predictions == -1)
        summary = {
            "total_transactions": len(df),
            "anomalies_detected": anomaly_count,
            "anomaly_percentage": (anomaly_count / len(df)) * 100,
            "output_file": output_filename
        }
        
        return JSONResponse(content={
            "message": "CSV processed successfully",
            "summary": summary,
            "download_url": f"/download/{output_filename}"
        })
        
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing CSV: {str(e)}")

@app.get("/download/{filename}")
async def download_file(filename: str):
    """Download processed CSV file"""
    if os.path.exists(filename):
        return FileResponse(filename, media_type="text/csv", filename=filename)
    else:
        raise HTTPException(status_code=404, detail="File not found")

@app.post("/retrain")
async def retrain_model():
    """Retrain the model with current data"""
    try:
        success = train_and_save_model()
        if success:
            return {"message": "Model retrained successfully"}
        else:
            raise HTTPException(status_code=500, detail="Failed to retrain model")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during retraining: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
