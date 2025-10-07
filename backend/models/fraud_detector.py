import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.utils.class_weight import compute_class_weight
import joblib
import os

class CreditCardFraudDetector:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        
    def load_and_preprocess_data(self, csv_path):
        """Load and preprocess the credit card dataset"""
        print("Loading dataset...")
        df = pd.read_csv(csv_path)
        
        # Basic data info
        print(f"Dataset shape: {df.shape}")
        print(f"Fraud cases: {df['Class'].sum()} ({df['Class'].mean()*100:.2f}%)")
        
        # Separate features and target
        X = df.drop('Class', axis=1)
        y = df['Class']
        
        return X, y
    
    def build_ann_model(self, input_dim):
        """Build Artificial Neural Network for binary classification using scikit-learn"""
        model = MLPClassifier(
            hidden_layer_sizes=(64, 32, 16),
            activation='relu',
            solver='adam',
            alpha=0.001,  # L2 regularization
            batch_size=256,
            learning_rate='adaptive',
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10
        )
        return model
    
    def train_model(self, csv_path, test_size=0.2):
        """Train the ANN model"""
        # Load and preprocess data
        X, y = self.load_and_preprocess_data(csv_path)
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Scale the features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Build the model
        self.model = self.build_ann_model(X_train_scaled.shape[1])
        
        # Calculate class weights for imbalanced dataset
        classes = np.unique(y_train)
        class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
        class_weight_dict = dict(zip(classes, class_weights))
        
        print("Training the model...")
        print(f"Class weights: {class_weight_dict}")
        
        # Train the model
        self.model.fit(X_train_scaled, y_train, sample_weight=class_weights[y_train])
        
        # Evaluate the model
        self.evaluate_model(X_test_scaled, y_test)
        
        # Save the model and scaler
        self.save_model()
        
        self.is_trained = True
        return self.model
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate the trained model"""
        y_pred_proba = self.model.predict_proba(X_test)[:, 1]  # Get probability for fraud class
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        print("\n=== Model Evaluation ===")
        print(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
    
    def predict(self, transaction_data):
        """Predict fraud probability for new transaction"""
        if not self.is_trained and not self.load_model():
            raise ValueError("Model is not trained or loaded!")
        
        # Ensure input is numpy array
        if isinstance(transaction_data, list):
            transaction_data = np.array(transaction_data).reshape(1, -1)
        elif len(transaction_data.shape) == 1:
            transaction_data = transaction_data.reshape(1, -1)
        
        # Scale the input
        transaction_scaled = self.scaler.transform(transaction_data)
        
        # Predict
        fraud_probability = self.model.predict_proba(transaction_scaled)[0][1]  # Probability for fraud class
        prediction = 1 if fraud_probability > 0.5 else 0
        
        return {
            'prediction': int(prediction),
            'fraud_probability': float(fraud_probability),
            'is_fraud': bool(prediction)
        }
    
    def save_model(self):
        """Save the trained model and scaler"""
        model_dir = "models"
        os.makedirs(model_dir, exist_ok=True)
        
        # Save the sklearn model
        joblib.dump(self.model, os.path.join(model_dir, "fraud_detection_model.pkl"))
        
        # Save the scaler
        joblib.dump(self.scaler, os.path.join(model_dir, "scaler.pkl"))
        
        print("Model and scaler saved successfully!")
    
    def load_model(self):
        """Load the trained model and scaler"""
        try:
            model_path = "models/fraud_detection_model.pkl"
            scaler_path = "models/scaler.pkl"
            
            if os.path.exists(model_path) and os.path.exists(scaler_path):
                self.model = joblib.load(model_path)
                self.scaler = joblib.load(scaler_path)
                self.is_trained = True
                print("Model and scaler loaded successfully!")
                return True
            else:
                print("Model files not found!")
                return False
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

if __name__ == "__main__":
    # Initialize the detector
    detector = CreditCardFraudDetector()
    
    # Try different dataset paths
    csv_paths = [
        "../creditcard.csv",          # Original Kaggle dataset
        "creditcard.csv",             # In current directory
        "sample_creditcard.csv"       # Sample dataset
    ]
    
    dataset_found = False
    for csv_path in csv_paths:
        if os.path.exists(csv_path):
            print(f"Found dataset: {csv_path}")
            model = detector.train_model(csv_path)
            print("Training completed!")
            dataset_found = True
            break
    
    if not dataset_found:
        print("No dataset found. Creating sample dataset...")
        from create_sample_data import create_sample_dataset
        csv_path = create_sample_dataset()
        model = detector.train_model(csv_path)
        print("Training completed with sample data!")