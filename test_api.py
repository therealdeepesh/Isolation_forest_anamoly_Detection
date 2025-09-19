import requests
import json
from datetime import datetime

# API base URL
BASE_URL = "http://localhost:8000"

def test_health():
    """Test the health endpoint"""
    print("🔍 Testing health endpoint...")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_single_transaction():
    """Test single transaction prediction"""
    print("🔍 Testing single transaction prediction...")
    
    # Sample transaction
    transaction = {
        "transactionDate": "2023-01-15",
        "quantity": 100.0,
        "pricePerUnit": 15.0,
        "totalAmount": 1500.0,
        "transactionType": "purchase",
        "marketName": "Market A"
    }
    
    response = requests.post(f"{BASE_URL}/predict/single", json=transaction)
    print(f"Status: {response.status_code}")
    print(f"Response: {response.json()}")
    print()

def test_batch_transactions():
    """Test batch transaction prediction"""
    print("🔍 Testing batch transaction prediction...")
    
    # Sample batch
    transactions = [
        {
            "transactionDate": "2023-01-15",
            "quantity": 100.0,
            "pricePerUnit": 15.0,
            "totalAmount": 1500.0,
            "transactionType": "purchase",
            "marketName": "Market A"
        },
        {
            "transactionDate": "2023-01-16",
            "quantity": 1.0,
            "pricePerUnit": 10.0,
            "totalAmount": 1000.0,  # Suspicious: much higher than expected
            "transactionType": "sale",
            "marketName": "Market B"
        }
    ]
    
    batch = {"transactions": transactions}
    
    response = requests.post(f"{BASE_URL}/predict/batch", json=batch)
    print(f"Status: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    print()

def test_csv_upload():
    """Test CSV file upload"""
    print("🔍 Testing CSV file upload...")
    
    # Check if sample CSV exists
    import os
    if os.path.exists("transactions_sample.csv"):
        with open("transactions_sample.csv", "rb") as f:
            files = {"file": ("transactions_sample.csv", f, "text/csv")}
            response = requests.post(f"{BASE_URL}/predict/csv", files=files)
        
        print(f"Status: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
    else:
        print("transactions_sample.csv not found, skipping CSV test")
    print()

if __name__ == "__main__":
    print("🚀 Testing Anomaly Detection API")
    print("=" * 50)
    
    try:
        test_health()
        test_single_transaction()
        test_batch_transactions()
        test_csv_upload()
        
        print("✅ All tests completed!")
        
    except requests.exceptions.ConnectionError:
        print("❌ Could not connect to API. Make sure the server is running at http://localhost:8000")
    except Exception as e:
        print(f"❌ Error during testing: {e}")
