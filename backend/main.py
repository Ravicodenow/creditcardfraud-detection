from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from api.schemas import TransactionRequest, PredictionResponse, BulkTransactionRequest, BulkPredictionResponse
from models.fraud_detector import CreditCardFraudDetector
import numpy as np
import os

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="API for detecting fraudulent credit card transactions using ANN",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize the fraud detector
detector = CreditCardFraudDetector()

@app.on_event("startup")
async def startup_event():
    """Load the trained model on startup"""
    if not detector.load_model():
        print("Warning: Could not load trained model. Please train the model first.")

@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Credit Card Fraud Detection API", "status": "running"}

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": detector.is_trained
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_fraud(transaction: TransactionRequest):
    """
    Predict whether a credit card transaction is fraudulent
    
    Args:
        transaction: Transaction features (30 features: Time, V1-V28, Amount)
    
    Returns:
        Prediction result with fraud probability
    """
    try:
        if not detector.is_trained:
            raise HTTPException(
                status_code=503, 
                detail="Model not loaded. Please ensure the model is trained and available."
            )
        
        # Validate input features length
        if len(transaction.features) != 30:
            raise HTTPException(
                status_code=400,
                detail=f"Expected 30 features, got {len(transaction.features)}. Features should be: Time, V1-V28, Amount"
            )
        
        # Make prediction
        result = detector.predict(transaction.features)
        
        # Create response message
        if result['is_fraud']:
            message = f"⚠️ FRAUD DETECTED! Probability: {result['fraud_probability']:.2%}"
        else:
            message = f"✅ Transaction appears legitimate. Fraud probability: {result['fraud_probability']:.2%}"
        
        return PredictionResponse(
            prediction=result['prediction'],
            fraud_probability=result['fraud_probability'],
            is_fraud=result['is_fraud'],
            message=message
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/predict-bulk", response_model=BulkPredictionResponse)
async def predict_fraud_bulk(request: BulkTransactionRequest):
    """
    Predict fraud for multiple transactions at once
    
    Args:
        request: List of transaction features (each with 30 features: Time, V1-V28, Amount)
    
    Returns:
        Bulk prediction results with summary statistics
    """
    try:
        if not detector.is_trained:
            raise HTTPException(
                status_code=503, 
                detail="Model not loaded. Please ensure the model is trained and available."
            )
        
        results = []
        fraud_count = 0
        
        # Validate and process all transactions
        for i, features in enumerate(request.transactions):
            if len(features) != 30:
                raise HTTPException(
                    status_code=400,
                    detail=f"Transaction {i+1}: Expected 30 features, got {len(features)}. Features should be: Time, V1-V28, Amount"
                )
        
        # Batch prediction for efficiency
        transaction_array = np.array(request.transactions)
        transaction_scaled = detector.scaler.transform(transaction_array)
        fraud_probabilities = detector.model.predict_proba(transaction_scaled)[:, 1]
        predictions = (fraud_probabilities > 0.5).astype(int)
        
        # Create individual results
        for i, (features, prob, pred) in enumerate(zip(request.transactions, fraud_probabilities, predictions)):
            is_fraud = bool(pred)
            if is_fraud:
                fraud_count += 1
                message = f"⚠️ FRAUD DETECTED! Probability: {prob:.2%}"
            else:
                message = f"✅ Transaction appears legitimate. Fraud probability: {prob:.2%}"
            
            results.append(PredictionResponse(
                prediction=int(pred),
                fraud_probability=float(prob),
                is_fraud=is_fraud,
                message=message
            ))
        
        # Create summary
        total_transactions = len(request.transactions)
        fraud_rate = fraud_count / total_transactions if total_transactions > 0 else 0
        avg_fraud_prob = float(np.mean(fraud_probabilities))
        
        summary = {
            "total_transactions": total_transactions,
            "fraud_detected": fraud_count,
            "legitimate_transactions": total_transactions - fraud_count,
            "fraud_rate": fraud_rate,
            "average_fraud_probability": avg_fraud_prob
        }
        
        return BulkPredictionResponse(
            results=results,
            summary=summary
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/train")
async def train_model():
    """
    Train the fraud detection model
    Note: This endpoint is for demonstration. In production, training would be done separately.
    """
    try:
        csv_path = "creditcard.csv"
        if not os.path.exists(csv_path):
            raise HTTPException(
                status_code=404,
                detail="Dataset not found. Please ensure creditcard.csv is in the root directory."
            )
        
        # Train the model
        detector.train_model(csv_path)
        
        return {
            "status": "success",
            "message": "Model trained successfully!",
            "model_loaded": detector.is_trained
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)