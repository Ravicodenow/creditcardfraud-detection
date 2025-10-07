#!/bin/bash

# Train the fraud detection model
echo "🤖 Training Credit Card Fraud Detection Model"
echo "============================================="

# Check if dataset exists
if [ ! -f "../creditcard.csv" ]; then
    echo "❌ Dataset not found!"
    echo "📥 Please download creditcard.csv from Kaggle and place it in the project root"
    exit 1
fi

# Activate virtual environment
if [ -d "venv" ]; then
    source venv/bin/activate
else
    echo "❌ Virtual environment not found. Run setup.sh first."
    exit 1
fi

# Copy dataset to backend directory
cp ../creditcard.csv .

# Train the model
echo "🏋️  Starting model training..."
python models/fraud_detector.py

if [ $? -eq 0 ]; then
    echo "✅ Model training completed successfully!"
    echo "📁 Model saved to: models/fraud_detection_model.h5"
    echo "📁 Scaler saved to: models/scaler.pkl"
else
    echo "❌ Model training failed!"
    exit 1
fi