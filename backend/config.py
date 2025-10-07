# Configuration file for Credit Card Fraud Detection System

# API Configuration
API_HOST = "0.0.0.0"
API_PORT = 8000
API_RELOAD = True

# Frontend Configuration  
FRONTEND_HOST = "0.0.0.0"
FRONTEND_PORT = 8501

# Model Configuration
MODEL_PATH = "models/fraud_detection_model.h5"
SCALER_PATH = "models/scaler.pkl"
DATASET_PATH = "creditcard.csv"

# Training Parameters
TEST_SIZE = 0.2
EPOCHS = 50
BATCH_SIZE = 256
RANDOM_STATE = 42

# Model Architecture
HIDDEN_LAYERS = [64, 32, 16]
DROPOUT_RATES = [0.3, 0.3, 0.2]
ACTIVATION = "relu"
OUTPUT_ACTIVATION = "sigmoid"
OPTIMIZER = "adam"
LOSS = "binary_crossentropy"

# Feature Configuration
N_FEATURES = 30  # 28 V features + Time + Amount
FEATURE_NAMES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]