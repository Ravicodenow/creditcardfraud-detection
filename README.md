# Credit Card Fraud Detection System

A complete machine learning web application for detecting fraudulent credit card transactions using Artificial Neural Networks (ANN), FastAPI backend, and Streamlit frontend.

## 🎯 Project Overview

This project implements a binary classification system to predict whether a credit card transaction is fraudulent or legitimate. It helps financial institutions prevent losses and improve security.

## 🏗️ Architecture

```
Credit Card Fraud Detection/
├── backend/                 # FastAPI Backend
│   ├── api/
│   │   └── schemas.py      # Pydantic models
│   ├── models/
│   │   └── fraud_detector.py  # ANN model implementation
│   ├── main.py             # FastAPI application
│   └── run_backend.sh      # Backend startup script
├── frontend/               # Streamlit Frontend  
│   ├── app.py             # Streamlit application
│   └── run_frontend.sh    # Frontend startup script
├── creditcard.csv         # Dataset (to be downloaded)
├── requirements.txt       # Project dependencies
├── start_backend.sh       # Backend launcher script
├── start_frontend.sh      # Frontend launcher script
├── start.sh              # Master script (runs both services)
└── README.md             # Project documentation
```

## 🧠 Machine Learning Model

### ANN Architecture:
- **Input Layer**: 30 features (29 anonymized + Amount)
- **Hidden Layers**: 
  - Layer 1: 64 neurons (ReLU, Dropout 0.3)
  - Layer 2: 32 neurons (ReLU, Dropout 0.3)  
  - Layer 3: 16 neurons (ReLU, Dropout 0.2)
- **Output Layer**: 1 neuron (Sigmoid activation)
- **Optimizer**: Adam
- **Loss Function**: Binary Crossentropy
- **Metrics**: Accuracy, Precision, Recall

### Features:
- Handles class imbalance with weighted training
- Dropout regularization to prevent overfitting
- Standardized feature scaling
- Model persistence with joblib

## 📊 Dataset

**Source**: [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/mlg-ulb/creditcardfraud)

**Features**:
- **Time**: Seconds elapsed between transactions
- **V1-V28**: Anonymized features (PCA transformed)
- **Amount**: Transaction amount
- **Class**: Target variable (0=Legitimate, 1=Fraud)

**Dataset Characteristics**:
- ~284K transactions
- ~0.17% fraud rate (highly imbalanced)
- All features are numerical

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip
- Virtual environment (recommended)

### 1. Download Dataset
```bash
# Download from Kaggle and place in project root
wget https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/download
# Extract creditcard.csv to project root directory
```

### 2. Install Dependencies
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate   # On Windows

# Install all required packages
pip install -r requirements.txt
```

## 🎯 Running the Application

### Option 1: Run Both Services Together (Recommended)
```bash
# Make script executable (first time only)
chmod +x start.sh

# Start both backend and frontend
./start.sh
```

This will:
- ✅ Automatically set up virtual environment
- ✅ Install all dependencies
- ✅ Train the model if not found
- ✅ Start backend server on http://localhost:8000
- ✅ Start frontend app on http://localhost:8501
- ✅ Monitor both services and handle cleanup
- ✅ Create log files for debugging

**Access Points:**
- 🌐 **Frontend (Streamlit)**: http://localhost:8501
- 🔗 **Backend (FastAPI)**: http://localhost:8000  
- 📚 **API Documentation**: http://localhost:8000/docs

### Option 2: Run Services Separately

#### Start Backend Only
```bash
# Make script executable (first time only)
chmod +x start_backend.sh

# Start backend server
./start_backend.sh
```

#### Start Frontend Only (in another terminal)
```bash
# Make script executable (first time only)  
chmod +x start_frontend.sh

# Start frontend application
./start_frontend.sh
```

### Option 3: Manual Setup

#### Backend Setup
```bash
cd backend
source ../venv/bin/activate
python models/fraud_detector.py  # Train model if needed
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

#### Frontend Setup (New Terminal)
```bash
cd frontend
source ../venv/bin/activate
streamlit run app.py --server.port 8501 --server.address 0.0.0.0
```

## 🛑 Stopping the Application

- **If using start.sh**: Press `Ctrl+C` in the terminal
- **If running separately**: Press `Ctrl+C` in each terminal window
- **Force stop**: `pkill -f "uvicorn\|streamlit"`

## 📋 Logs and Debugging

When using `start.sh`, logs are saved to:
- `backend.log` - Backend server logs
- `frontend.log` - Frontend application logs

Check these files if you encounter any issues.

## 🔧 Troubleshooting

### Common Issues:

1. **Port Already in Use**
   ```bash
   # Kill processes using the ports
   lsof -ti:8000 | xargs kill -9  # Backend port
   lsof -ti:8501 | xargs kill -9  # Frontend port
   ```

2. **Virtual Environment Issues**
   ```bash
   # Remove and recreate virtual environment
   rm -rf venv
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Model Not Found**
   ```bash
   # Manually train the model
   cd backend
   python models/fraud_detector.py
   ```

4. **Permission Denied on Scripts**
   ```bash
   # Make scripts executable
   chmod +x start.sh start_backend.sh start_frontend.sh
   ```

5. **Package Installation Errors**
   ```bash
   # Upgrade pip and try again
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

### Getting Help:
- Check the log files for detailed error messages
- Ensure all prerequisites are installed
- Verify the dataset file `creditcard.csv` is in the project root
- Make sure ports 8000 and 8501 are available

## 🔧 API Endpoints

### FastAPI Backend (Port 8000)

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Root endpoint |
| `/health` | GET | Health check |
| `/predict` | POST | Predict fraud for transaction |
| `/train` | POST | Train the model |
| `/docs` | GET | Interactive API documentation |

### Example Request:
```json
{
  "features": [0.0, -1.36, -0.07, 2.54, 1.38, -0.34, 0.46, ...]
}
```

### Example Response:
```json
{
  "prediction": 1,
  "fraud_probability": 0.89,
  "is_fraud": true,
  "message": "⚠️ FRAUD DETECTED! Probability: 89.00%"
}
```

## 🎨 Frontend Features

### Streamlit App (Port 8501)

1. **Manual Input**: Enter transaction features manually
2. **Sample Transaction**: Generate and analyze random transactions  
3. **Bulk Analysis**: Upload CSV files for batch processing
4. **Visualizations**: 
   - Fraud probability gauge
   - Risk assessment metrics
   - Distribution charts
   - Real-time predictions

## 📈 Model Performance

Expected performance metrics:
- **Accuracy**: ~99.9%
- **Precision**: ~85-90% 
- **Recall**: ~75-85%
- **ROC AUC**: ~97-99%

*Note: Performance may vary based on dataset and training parameters*

## 🔒 Security Considerations

- Input validation on all API endpoints
- CORS configuration for frontend access
- Error handling and logging
- Model versioning and persistence

## 🛠️ Technology Stack

**Backend**:
- FastAPI (Web framework)
- TensorFlow/Keras (Deep learning)
- Scikit-learn (Preprocessing, metrics)
- Pandas/NumPy (Data manipulation)
- Uvicorn (ASGI server)

**Frontend**:
- Streamlit (Web interface)
- Plotly (Visualizations)
- Requests (API communication)

**Machine Learning**:
- Artificial Neural Networks
- Binary Classification
- Feature Scaling
- Class Imbalance Handling

## 📝 Usage Examples

### 1. Single Prediction
Access the Streamlit interface and input transaction features manually or generate a sample transaction.

### 2. Batch Processing  
Upload a CSV file with multiple transactions for bulk analysis.

### 3. API Integration
Use the FastAPI endpoints to integrate fraud detection into existing systems.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is for educational purposes. Please ensure compliance with data privacy regulations when using real financial data.

## 🔗 Resources

- [Kaggle Dataset](https://www.kaggle.com/mlg-ulb/creditcardfraud)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [TensorFlow Documentation](https://www.tensorflow.org/)

## ⚠️ Disclaimer

This system is for educational and demonstration purposes. For production use in financial institutions, additional security measures, regulatory compliance, and thorough testing are required.