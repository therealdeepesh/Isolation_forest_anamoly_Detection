# Anomaly Detection FastAPI Application

This FastAPI application provides a REST API for detecting anomalies in transaction data using an Isolation Forest model.

## Features

- **Single Transaction Analysis**: Analyze individual transactions for anomalies
- **Batch Processing**: Process multiple transactions at once
- **CSV File Upload**: Upload CSV files for bulk anomaly detection
- **Model Retraining**: Retrain the model with new data
- **Health Monitoring**: Health check endpoints
- **Automatic Model Training**: Trains model on startup if not found

## API Endpoints

### Health Check
- `GET /` - Basic health check
- `GET /health` - Detailed health status

### Anomaly Detection
- `POST /predict/single` - Predict anomaly for a single transaction
- `POST /predict/batch` - Predict anomalies for multiple transactions
- `POST /predict/csv` - Upload CSV file for bulk prediction

### Model Management
- `POST /retrain` - Retrain the model with current data

### File Download
- `GET /download/{filename}` - Download processed CSV results

## Installation & Setup

### Method 1: Local Development

1. **Create Virtual Environment**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate
   
   # Linux/Mac
   python -m venv venv
   source venv/bin/activate
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application**
   ```bash
   python app.py
   ```
   
   Or using uvicorn directly:
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000 --reload
   ```

3. **Access the API**
   - API: http://localhost:8000
   - Interactive Docs: http://localhost:8000/docs
   - Alternative Docs: http://localhost:8000/redoc

### Method 2: Docker

1. **Build and Run with Docker Compose**
   ```bash
   docker-compose up --build
   ```

2. **Or build and run manually**
   ```bash
   docker build -t anomaly-detection-api .
   docker run -p 8000:8000 anomaly-detection-api
   ```

## Testing the API

Run the test script to verify all endpoints:

```bash
python test_api.py
```

### Manual Testing Examples

#### Single Transaction
```bash
curl -X POST "http://localhost:8000/predict/single" \
     -H "Content-Type: application/json" \
     -d '{
       "transactionDate": "2023-01-15",
       "quantity": 100.0,
       "pricePerUnit": 15.0,
       "totalAmount": 1500.0,
       "transactionType": "purchase",
       "marketName": "Market A"
     }'
```

#### Batch Transactions
```bash
curl -X POST "http://localhost:8000/predict/batch" \
     -H "Content-Type: application/json" \
     -d '{
       "transactions": [
         {
           "transactionDate": "2023-01-15",
           "quantity": 100.0,
           "pricePerUnit": 15.0,
           "totalAmount": 1500.0,
           "transactionType": "purchase",
           "marketName": "Market A"
         }
       ]
     }'
```

#### CSV Upload
```bash
curl -X POST "http://localhost:8000/predict/csv" \
     -F "file=@transactions_sample.csv"
```

## Data Format

### Required CSV Columns
- `transactionDate`: Date in YYYY-MM-DD format
- `quantity`: Numeric quantity
- `pricePerUnit`: Price per unit
- `totalAmount`: Total transaction amount
- `transactionType`: Type of transaction (e.g., "purchase", "sale")
- `marketName`: Name of the market

### Response Format

#### Single/Batch Prediction
```json
{
  "is_anomaly": true,
  "anomaly_score": -0.234,
  "confidence": "medium"
}
```

#### CSV Processing
```json
{
  "message": "CSV processed successfully",
  "summary": {
    "total_transactions": 1000,
    "anomalies_detected": 30,
    "anomaly_percentage": 3.0,
    "output_file": "anomaly_results_20231215_143022.csv"
  },
  "download_url": "/download/anomaly_results_20231215_143022.csv"
}
```

## Model Information

- **Algorithm**: Isolation Forest
- **Features Used**:
  - Quantity
  - Price per unit
  - Price ratio (actual vs expected total)
  - Transaction type (encoded)
  - Market name (encoded)
  - Day of week
- **Contamination Rate**: 3% (configurable)
- **Number of Trees**: 300

## Configuration

### Environment Variables
- `HOST`: Server host (default: 0.0.0.0)
- `PORT`: Server port (default: 8000)

### Model Parameters
You can modify model parameters in the `train_and_save_model()` function:
- `n_estimators`: Number of trees (default: 300)
- `contamination`: Expected anomaly rate (default: 0.03)
- `random_state`: Random seed (default: 42)

## Production Deployment

### Security Considerations
- Add authentication/authorization
- Implement rate limiting
- Add input validation and sanitization
- Use HTTPS in production
- Set up proper logging

### Scaling
- Use multiple workers: `uvicorn app:app --workers 4`
- Deploy behind a reverse proxy (nginx)
- Consider using container orchestration (Kubernetes)

### Monitoring
- Add health checks for load balancers
- Implement metrics collection
- Set up alerting for model performance

## File Structure

```
├── app.py                      # Main FastAPI application
├── run_anomaly_detection.py    # Original standalone script
├── test_api.py                 # API testing script
├── requirements.txt            # Python dependencies
├── Dockerfile                  # Docker configuration
├── docker-compose.yml          # Docker Compose configuration
├── transactions_dataset.csv    # Training dataset
├── transactions_sample.csv     # Sample data for testing
├── isolation_forest_model.pkl  # Trained model (generated)
├── scaler.pkl                  # Feature scaler (generated)
└── README.md                   # This file
```

## Troubleshooting

### Common Issues

1. **Model not loading**: Ensure `transactions_dataset.csv` exists for training
2. **Import errors**: Install all requirements with `pip install -r requirements.txt`
3. **Port conflicts**: Change port in docker-compose.yml or when running locally
4. **CSV format errors**: Ensure CSV has all required columns with correct names

### Logs
Check application logs for detailed error messages and debugging information.
