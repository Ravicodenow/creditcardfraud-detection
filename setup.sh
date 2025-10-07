#!/bin/bash

# Credit Card Fraud Detection - Project Setup Script
echo "🎯 Credit Card Fraud Detection System Setup"
echo "=========================================="
echo ""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ Python 3 is not installed. Please install Python 3.8+ first.${NC}"
    exit 1
fi

echo -e "${GREEN}✅ Python 3 found${NC}"

# Check if dataset exists
if [ ! -f "creditcard.csv" ]; then
    echo -e "${YELLOW}⚠️  Dataset not found!${NC}"
    echo "📥 Please download the dataset from:"
    echo "   https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud"
    echo "📁 Extract creditcard.csv to the project root directory"
    echo ""
    read -p "Press Enter when you have the dataset ready..."
fi

# Make scripts executable
echo -e "${BLUE}🔧 Making scripts executable...${NC}"
chmod +x backend/run_backend.sh
chmod +x frontend/run_frontend.sh

# Setup Backend
echo -e "${BLUE}🔧 Setting up backend...${NC}"
cd backend

if [ ! -d "venv" ]; then
    echo "📦 Creating backend virtual environment..."
    python3 -m venv venv
fi

echo "🔄 Activating backend virtual environment..."
source venv/bin/activate

echo "📚 Installing backend dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo -e "${GREEN}✅ Backend setup complete${NC}"

# Return to project root
cd ..

# Setup Frontend
echo -e "${BLUE}🔧 Setting up frontend...${NC}"
cd frontend

if [ ! -d "venv" ]; then
    echo "📦 Creating frontend virtual environment..."
    python3 -m venv venv
fi

echo "🔄 Activating frontend virtual environment..."
source venv/bin/activate

echo "📚 Installing frontend dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

echo -e "${GREEN}✅ Frontend setup complete${NC}"

# Return to project root
cd ..

# Train model if dataset exists
if [ -f "creditcard.csv" ]; then
    echo ""
    echo -e "${YELLOW}🤖 Would you like to train the model now? (This may take several minutes)${NC}"
    read -p "Train model? (y/N): " train_choice
    
    if [[ $train_choice =~ ^[Yy]$ ]]; then
        echo -e "${BLUE}🏋️  Training the fraud detection model...${NC}"
        cd backend
        source venv/bin/activate
        cp ../creditcard.csv .
        python models/fraud_detector.py
        cd ..
        echo -e "${GREEN}✅ Model training complete${NC}"
    fi
fi

echo ""
echo -e "${GREEN}🎉 Setup Complete!${NC}"
echo "================================"
echo ""
echo -e "${BLUE}📋 Next Steps:${NC}"
echo ""
echo "1️⃣  Start the backend server:"
echo "   cd backend && ./run_backend.sh"
echo ""
echo "2️⃣  Start the frontend app (in new terminal):"
echo "   cd frontend && ./run_frontend.sh"
echo ""
echo "3️⃣  Access the application:"
echo "   🌐 Frontend: http://localhost:8501"
echo "   📚 API Docs: http://localhost:8000/docs"
echo ""
echo -e "${YELLOW}💡 Tips:${NC}"
echo "   • Keep both servers running in separate terminals"
echo "   • The frontend needs the backend to be running"
echo "   • Check the README.md for detailed documentation"
echo ""
echo -e "${GREEN}Happy fraud detecting! 🕵️‍♂️${NC}"