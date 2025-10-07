#!/bin/bash

# Credit Card Fraud Detection - Backend Server
echo "🚀 Starting Credit Card Fraud Detection Backend Server..."
echo "=================================================="

# Navigate to backend directory
cd backend

# Check if virtual environment exists in the root directory
if [ ! -d "../venv" ]; then
    echo "📦 Creating virtual environment..."
    cd ..
    python3 -m venv venv
    cd backend
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source ../venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r ../requirements.txt

# Check if model exists
if [ ! -f "models/fraud_detection_model.pkl" ]; then
    echo "⚠️  Model not found. Training model first..."
    echo "📊 Training fraud detection model..."
    python models/fraud_detector.py
fi

# Start the server
echo "🌐 Starting FastAPI server on http://localhost:8000"
echo "📚 API Documentation available at: http://localhost:8000/docs"
echo "🛑 Press Ctrl+C to stop the server"
echo ""

uvicorn main:app --reload --host 0.0.0.0 --port 8000