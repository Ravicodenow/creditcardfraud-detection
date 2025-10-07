#!/bin/bash

# Credit Card Fraud Detection - Complete Application Launcher
echo "🚀 Credit Card Fraud Detection Application"
echo "=========================================="
echo "🎯 Starting both Backend and Frontend services..."
echo ""

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔄 Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
./venv/bin/pip install -r requirements.txt

# Function to handle cleanup on exit
cleanup() {
    echo ""
    echo "🛑 Shutting down services..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    echo "✅ Services stopped successfully"
    exit 0
}

# Set up signal handlers
trap cleanup SIGINT SIGTERM

# Start Backend Server
echo ""
echo "🔧 Starting Backend Server..."
echo "==============================="
cd backend

# Check if model exists
if [ ! -f "models/fraud_detection_model.pkl" ]; then
    echo "⚠️  Model not found. Training model first..."
    echo "📊 Training fraud detection model..."
    ../venv/bin/python models/fraud_detector.py
fi

# Start backend in background
../venv/bin/uvicorn main:app --reload --host 0.0.0.0 --port 8000 > ../backend.log 2>&1 &
BACKEND_PID=$!

# Wait a bit for backend to start
sleep 3

# Check if backend started successfully
if ps -p $BACKEND_PID > /dev/null; then
    echo "✅ Backend server started successfully (PID: $BACKEND_PID)"
    echo "🌐 Backend running on: http://localhost:8000"
    echo "📚 API Documentation: http://localhost:8000/docs"
else
    echo "❌ Failed to start backend server"
    echo "📋 Check backend.log for details"
    exit 1
fi

# Start Frontend Application
echo ""
echo "🎨 Starting Frontend Application..."
echo "==================================="
cd ../frontend

# Start frontend in background
../venv/bin/streamlit run app.py --server.port 8501 --server.address 0.0.0.0 > ../frontend.log 2>&1 &
FRONTEND_PID=$!

# Wait a bit for frontend to start
sleep 5

# Check if frontend started successfully
if ps -p $FRONTEND_PID > /dev/null; then
    echo "✅ Frontend application started successfully (PID: $FRONTEND_PID)"
    echo "🌐 Frontend running on: http://localhost:8501"
else
    echo "❌ Failed to start frontend application"
    echo "📋 Check frontend.log for details"
    kill $BACKEND_PID 2>/dev/null
    exit 1
fi

# Display status
echo ""
echo "🎉 Application started successfully!"
echo "===================================="
echo "🔗 Frontend URL: http://localhost:8501"
echo "🔗 Backend URL:  http://localhost:8000"
echo "📖 API Docs:     http://localhost:8000/docs"
echo ""
echo "📋 Logs:"
echo "   Backend: backend.log"
echo "   Frontend: frontend.log"
echo ""
echo "🛑 Press Ctrl+C to stop both services"
echo ""

# Keep the script running and monitor processes
while true; do
    # Check if both processes are still running
    if ! ps -p $BACKEND_PID > /dev/null; then
        echo "❌ Backend server stopped unexpectedly"
        kill $FRONTEND_PID 2>/dev/null
        exit 1
    fi
    
    if ! ps -p $FRONTEND_PID > /dev/null; then
        echo "❌ Frontend application stopped unexpectedly"
        kill $BACKEND_PID 2>/dev/null
        exit 1
    fi
    
    sleep 5
done