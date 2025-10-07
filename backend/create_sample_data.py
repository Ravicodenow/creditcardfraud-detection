import pandas as pd
import numpy as np
from sklearn.datasets import make_classification
import os

def create_sample_dataset():
    """Create a sample credit card fraud dataset for testing"""
    print("Creating sample dataset...")
    
    # Generate synthetic dataset similar to credit card fraud data
    X, y = make_classification(
        n_samples=10000,
        n_features=30,
        n_informative=20,
        n_redundant=5,
        n_clusters_per_class=1,
        weights=[0.99, 0.01],  # Imbalanced like real fraud data
        flip_y=0.01,
        random_state=42
    )
    
    # Create feature names
    feature_names = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    
    # Create DataFrame
    df = pd.DataFrame(X, columns=feature_names)
    
    # Adjust Time and Amount to be more realistic
    df['Time'] = np.random.uniform(0, 172800, size=len(df))  # 48 hours in seconds
    df['Amount'] = np.random.exponential(88.3, size=len(df))  # Realistic transaction amounts
    
    # Add target
    df['Class'] = y
    
    # Save to CSV
    csv_path = 'sample_creditcard.csv'
    df.to_csv(csv_path, index=False)
    
    print(f"Sample dataset created with {len(df)} transactions")
    print(f"Fraud rate: {y.mean():.3f}")
    print(f"Saved to: {csv_path}")
    
    return csv_path

if __name__ == "__main__":
    create_sample_dataset()