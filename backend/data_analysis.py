import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import os

def analyze_dataset(csv_path="creditcard.csv"):
    """
    Perform exploratory data analysis on the credit card dataset
    """
    print("🔍 Credit Card Fraud Detection - Data Analysis")
    print("=" * 50)
    
    # Check if dataset exists
    if not os.path.exists(csv_path):
        print(f"❌ Dataset not found at {csv_path}")
        print("📥 Please download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        return
    
    # Load the dataset
    print("📊 Loading dataset...")
    df = pd.read_csv(csv_path)
    
    # Basic information
    print("\n📈 Dataset Overview:")
    print(f"   Shape: {df.shape}")
    print(f"   Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    # Target distribution
    fraud_count = df['Class'].sum()
    total_count = len(df)
    fraud_rate = fraud_count / total_count
    
    print(f"\n🎯 Target Distribution:")
    print(f"   Total transactions: {total_count:,}")
    print(f"   Legitimate: {total_count - fraud_count:,} ({(1-fraud_rate)*100:.2f}%)")
    print(f"   Fraudulent: {fraud_count:,} ({fraud_rate*100:.3f}%)")
    print(f"   Imbalance ratio: 1:{int(1/fraud_rate)}")
    
    # Missing values
    missing_values = df.isnull().sum().sum()
    print(f"\n🔍 Data Quality:")
    print(f"   Missing values: {missing_values}")
    print(f"   Duplicate rows: {df.duplicated().sum()}")
    
    # Feature statistics
    print(f"\n📊 Feature Statistics:")
    print(f"   Time range: {df['Time'].min():.0f} - {df['Time'].max():.0f} seconds")
    print(f"   Amount range: ${df['Amount'].min():.2f} - ${df['Amount'].max():.2f}")
    print(f"   Amount mean: ${df['Amount'].mean():.2f}")
    print(f"   Amount median: ${df['Amount'].median():.2f}")
    
    # Fraud vs legitimate amount comparison
    fraud_amounts = df[df['Class'] == 1]['Amount']
    legit_amounts = df[df['Class'] == 0]['Amount']
    
    print(f"\n💰 Amount Analysis:")
    print(f"   Fraud avg amount: ${fraud_amounts.mean():.2f}")
    print(f"   Legit avg amount: ${legit_amounts.mean():.2f}")
    print(f"   Fraud median amount: ${fraud_amounts.median():.2f}")
    print(f"   Legit median amount: ${legit_amounts.median():.2f}")
    
    # Create visualizations
    create_visualizations(df)
    
    return df

def create_visualizations(df):
    """Create visualizations for the dataset"""
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Credit Card Fraud Detection - Dataset Analysis', fontsize=16, fontweight='bold')
    
    # 1. Class distribution
    class_counts = df['Class'].value_counts()
    axes[0, 0].pie(class_counts.values, labels=['Legitimate', 'Fraud'], autopct='%1.3f%%', 
                   colors=['lightgreen', 'lightcoral'])
    axes[0, 0].set_title('Transaction Class Distribution')
    
    # 2. Amount distribution by class
    fraud_amounts = df[df['Class'] == 1]['Amount']
    legit_amounts = df[df['Class'] == 0]['Amount']
    
    axes[0, 1].hist([legit_amounts, fraud_amounts], bins=50, alpha=0.7, 
                    label=['Legitimate', 'Fraud'], color=['green', 'red'])
    axes[0, 1].set_xlabel('Amount ($)')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Amount Distribution by Class')
    axes[0, 1].legend()
    axes[0, 1].set_xlim(0, 1000)  # Focus on smaller amounts
    
    # 3. Time distribution
    axes[0, 2].hist(df['Time'], bins=50, alpha=0.7, color='blue')
    axes[0, 2].set_xlabel('Time (seconds)')
    axes[0, 2].set_ylabel('Frequency')
    axes[0, 2].set_title('Transaction Time Distribution')
    
    # 4. Amount box plot by class
    df_plot = df.copy()
    df_plot['Class_Label'] = df_plot['Class'].map({0: 'Legitimate', 1: 'Fraud'})
    sns.boxplot(data=df_plot[df_plot['Amount'] < 100], x='Class_Label', y='Amount', ax=axes[1, 0])
    axes[1, 0].set_title('Amount Distribution by Class (< $100)')
    
    # 5. Correlation heatmap for a few V features
    v_features = ['V1', 'V2', 'V3', 'V4', 'V5', 'V6', 'V7', 'V8', 'V9', 'V10']
    corr_matrix = df[v_features + ['Class']].corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1, 1])
    axes[1, 1].set_title('Correlation Matrix (Sample V Features)')
    
    # 6. Feature importance preview (V features with highest correlation to Class)
    v_cols = [col for col in df.columns if col.startswith('V')]
    correlations = df[v_cols + ['Class']].corr()['Class'].abs().sort_values(ascending=False)[1:]  # Exclude Class itself
    top_features = correlations.head(10)
    
    axes[1, 2].barh(top_features.index, top_features.values, color='skyblue')
    axes[1, 2].set_xlabel('Absolute Correlation with Class')
    axes[1, 2].set_title('Top 10 V Features by Correlation')
    
    plt.tight_layout()
    plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n📊 Visualizations created and saved as 'dataset_analysis.png'")

def generate_sample_data_info():
    """Generate information about what sample data should look like"""
    
    print("\n📋 Sample Transaction Format:")
    print("=" * 40)
    print("Features (30 total):")
    print("  1. Time: Seconds elapsed since first transaction")
    print("  2-29. V1-V28: PCA-transformed anonymized features")
    print("  30. Amount: Transaction amount in dollars")
    print()
    print("Example legitimate transaction:")
    print([0.0, -1.359, -0.0728, 2.536, 1.378, -0.338, 0.462, 0.24, 0.0987, 
           0.364, 0.0908, -0.552, -0.618, -0.991, -0.311, 1.468, -0.470, 
           0.208, 0.0258, 0.404, 0.251, -0.0183, 0.278, -0.110, 0.0669, 
           0.129, -0.189, 0.134, -0.0211, 149.62])
    print("\nTarget: 0 (Legitimate) or 1 (Fraud)")

if __name__ == "__main__":
    # Try to find dataset in current directory or parent directory
    csv_paths = ["creditcard.csv", "../creditcard.csv"]
    
    dataset_found = False
    for path in csv_paths:
        if os.path.exists(path):
            analyze_dataset(path)
            dataset_found = True
            break
    
    if not dataset_found:
        print("❌ Dataset not found!")
        print("📥 Please download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print("📁 Place creditcard.csv in the current directory or parent directory")
        generate_sample_data_info()