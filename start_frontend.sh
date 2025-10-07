#!/bin/bash

# Credit Card Fraud Detection - Frontend Application
echo "🎨 Starting Credit Card Fraud Detection Frontend..."
echo "================================================="

# Navigate to frontend directory
cd frontend

# Check if virtual environment exists in the root directory
if [ ! -d "../venv" ]; then
    echo "📦 Creating virtual environment..."
    cd ..
    python3 -m venv venv
    cd frontend
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source ../venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install -r ../requirements.txt

# Start the Streamlit app
echo "🌐 Starting Streamlit app on http://localhost:8501"
echo "🛑 Press Ctrl+C to stop the application"
echo ""
echo "💡 Make sure the backend server is running on http://localhost:8000"
echo ""

streamlit run app.py --server.port 8501 --server.address 0.0.0.0