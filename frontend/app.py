import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json

# Page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .fraud-alert {
        background-color: #ff5252;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #d32f2f;
        box-shadow: 0 4px 8px rgba(255, 82, 82, 0.3);
        font-weight: bold;
    }
    .safe-alert {
        background-color: #4caf50;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #388e3c;
        box-shadow: 0 4px 8px rgba(76, 175, 80, 0.3);
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# API Configuration
API_BASE_URL = "http://localhost:8000"

def check_api_health():
    """Check if the API is running"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def predict_fraud(features):
    """Send prediction request to API"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json={"features": features},
            timeout=10
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.text}")
            return None
    except Exception as e:
        st.error(f"Connection Error: {str(e)}")
        return None

def predict_fraud_bulk(transactions):
    """Send bulk prediction request to API"""
    try:
        response = requests.post(
            f"{API_BASE_URL}/predict-bulk",
            json={"transactions": transactions},
            timeout=30
        )
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API Error: {response.text}")
            return None
    except Exception as e:
        st.error(f"Connection Error: {str(e)}")
        return None

def generate_sample_transaction():
    """Generate a sample transaction with realistic values"""
    # Generate 28 anonymized features (V1-V28) with realistic distributions
    v_features = np.random.normal(0, 1, 28).tolist()
    
    # Time feature (seconds elapsed since first transaction)
    time_feature = np.random.uniform(0, 172800)  # 48 hours
    
    # Amount feature (transaction amount)
    amount_feature = np.random.exponential(88.3)  # Based on real dataset distribution
    
    return [time_feature] + v_features + [amount_feature]

def main():
    # Header
    st.markdown('<h1 class="main-header">💳 Credit Card Fraud Detection</h1>', unsafe_allow_html=True)
    st.markdown("### Powered by Artificial Neural Networks")
    
    # API Health Check
    api_status = check_api_health()
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if api_status:
            st.success("🟢 API Connected")
        else:
            st.error("🔴 API Disconnected - Please start the backend server")
            st.info("Run: `uvicorn main:app --reload` in the backend directory")
    
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 Configuration")
        
        input_method = st.radio(
            "Choose Input Method:",
            ["Manual Input", "Sample Transaction", "Bulk CSV Upload"]
        )
        
        st.markdown("---")
        st.markdown("### 📊 About the Model")
        st.info("""
        **ANN Architecture:**
        - Input Layer: 30 features
        - Hidden Layers: 64 → 32 → 16 neurons
        - Output Layer: Sigmoid activation
        - Dropout: 0.2-0.3 for regularization
        """)
    
    # Main content area
    if input_method == "Manual Input":
        st.header("🔢 Manual Feature Input")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Transaction Details")
            time_val = st.number_input("Time (seconds since first transaction)", 
                                     value=0.0, min_value=0.0)
            amount_val = st.number_input("Amount ($)", 
                                       value=100.0, min_value=0.0)
        
        with col2:
            st.subheader("Anonymized Features (V1-V28)")
            st.info("These are PCA-transformed features from the original dataset")
        
        # Create input fields for V1-V28 features
        v_features = []
        cols = st.columns(4)
        for i in range(28):
            with cols[i % 4]:
                v_val = st.number_input(f"V{i+1}", value=0.0, 
                                      key=f"v{i+1}", format="%.6f")
                v_features.append(v_val)
        
        features = [time_val] + v_features + [amount_val]
        
        if st.button("🔍 Predict Fraud", type="primary"):
            if api_status:
                with st.spinner("Analyzing transaction..."):
                    result = predict_fraud(features)
                    if result:
                        display_prediction_result(result)
            else:
                st.error("API is not available. Please start the backend server.")
    
    elif input_method == "Sample Transaction":
        st.header("🎲 Sample Transaction Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.info("Click the button below to generate and analyze a random transaction")
        
        with col2:
            if st.button("🎯 Generate & Predict", type="primary"):
                if api_status:
                    features = generate_sample_transaction()
                    
                    # Display transaction details
                    st.subheader("Generated Transaction:")
                    df_features = pd.DataFrame({
                        'Feature': ['Time', 'Amount'] + [f'V{i}' for i in range(1, 29)],
                        'Value': [features[0], features[-1]] + features[1:29]
                    })
                    
                    col_a, col_b = st.columns(2)
                    with col_a:
                        st.metric("Time", f"{features[0]:.2f} seconds")
                        st.metric("Amount", f"${features[-1]:.2f}")
                    
                    with col_b:
                        st.dataframe(df_features, height=200)
                    
                    # Make prediction
                    with st.spinner("Analyzing transaction..."):
                        result = predict_fraud(features)
                        if result:
                            display_prediction_result(result)
                else:
                    st.error("API is not available. Please start the backend server.")
    
    else:  # Bulk CSV Upload
        st.header("📄 Bulk CSV Analysis")
        
        uploaded_file = st.file_uploader(
            "Upload CSV file with transaction data",
            type=['csv'],
            help="CSV should have 30 columns (Time, V1-V28, Amount) or 31 columns (with Class column)"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                st.success(f"Loaded {len(df)} transactions")
                
                # Handle both 30 and 31 column formats
                if df.shape[1] == 31:
                    st.info("🔍 Detected 31 columns - assuming last column is 'Class' (target). Removing it for prediction.")
                    # Remove the Class column (target) if present
                    if 'Class' in df.columns:
                        df = df.drop('Class', axis=1)
                    else:
                        # If no 'Class' column, remove the last column
                        df = df.iloc[:, :-1]
                elif df.shape[1] == 30:
                    st.info("✅ Detected 30 columns - perfect for prediction!")
                else:
                    st.error(f"❌ Expected 30 or 31 columns, got {df.shape[1]}. Please check your CSV format.")
                    st.info("""
                    **Expected format:**
                    - **30 columns**: Time, V1, V2, ..., V28, Amount
                    - **31 columns**: Time, V1, V2, ..., V28, Amount, Class (target will be removed)
                    """)
                    return
                
                # Show data preview
                with st.expander("📊 Data Preview"):
                    st.dataframe(df.head(), use_container_width=True)
                
                # Batch size selection
                batch_size = st.selectbox(
                    "Select batch size for processing:",
                    [100, 500, 1000, 2000, 5000],
                    index=1,
                    help="Larger batches are faster but use more memory"
                )
                
                max_rows = st.number_input(
                    "Maximum rows to process (0 = all):",
                    min_value=0,
                    max_value=len(df),
                    value=min(1000, len(df)),
                    help="Limit processing for faster results"
                )
                
                if st.button("🔍 Analyze Transactions", type="primary"):
                    if api_status:
                        # Limit rows if specified
                        if max_rows > 0:
                            df_subset = df.head(max_rows)
                        else:
                            df_subset = df
                        
                        analyze_bulk_transactions(df_subset, batch_size)
                    else:
                        st.error("API is not available. Please start the backend server.")
                        
            except Exception as e:
                st.error(f"Error reading CSV: {str(e)}")
                st.info("""
                **Troubleshooting:**
                - Ensure the CSV file is properly formatted
                - Check that all values are numeric (except headers)
                - Verify the file is not corrupted
                """)

def display_prediction_result(result):
    """Display prediction results with visualizations"""
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if result['is_fraud']:
            st.markdown(f"""
            <div class="fraud-alert">
                <h3>🚨 FRAUD DETECTED</h3>
                <p><strong>Confidence:</strong> {result['fraud_probability']:.2%}</p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="safe-alert">
                <h3>✅ LEGITIMATE</h3>
                <p><strong>Confidence:</strong> {(1-result['fraud_probability']):.2%}</p>
            </div>
            """, unsafe_allow_html=True)
    
    with col2:
        # Probability gauge
        fig = go.Figure(go.Indicator(
            mode = "gauge+number+delta",
            value = result['fraud_probability'] * 100,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Fraud Probability (%)"},
            delta = {'reference': 50},
            gauge = {
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkblue"},
                'steps': [
                    {'range': [0, 25], 'color': "lightgreen"},
                    {'range': [25, 75], 'color': "yellow"},
                    {'range': [75, 100], 'color': "red"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        fig.update_layout(height=250)
        st.plotly_chart(fig, use_container_width=True)
    
    with col3:
        # Risk assessment
        risk_level = "HIGH" if result['fraud_probability'] > 0.7 else "MEDIUM" if result['fraud_probability'] > 0.3 else "LOW"
        st.metric("Risk Level", risk_level)
        st.metric("Prediction", "FRAUD" if result['is_fraud'] else "LEGITIMATE")

def analyze_bulk_transactions(df, batch_size=500):
    """Analyze multiple transactions using bulk API"""
    
    # Convert DataFrame to list of lists
    transactions = df.values.tolist()
    total_transactions = len(transactions)
    
    st.info(f"🚀 Processing {total_transactions} transactions in batches of {batch_size}...")
    
    # Initialize results
    all_results = []
    overall_fraud_count = 0
    
    # Process in batches
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i in range(0, total_transactions, batch_size):
        batch_end = min(i + batch_size, total_transactions)
        batch_transactions = transactions[i:batch_end]
        
        status_text.text(f"Processing batch {i//batch_size + 1} ({i+1}-{batch_end} of {total_transactions})...")
        
        # Make bulk prediction
        result = predict_fraud_bulk(batch_transactions)
        
        if result:
            all_results.extend(result['results'])
            overall_fraud_count += result['summary']['fraud_detected']
        else:
            st.error(f"Failed to process batch {i//batch_size + 1}")
            break
        
        # Update progress
        progress_bar.progress((batch_end) / total_transactions)
    
    status_text.text("✅ Processing complete!")
    
    if all_results:
        # Overall statistics
        fraud_rate = overall_fraud_count / total_transactions
        avg_prob = np.mean([r['fraud_probability'] for r in all_results])
        
        # Display summary
        st.markdown("## 📊 Analysis Results")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Transactions", f"{total_transactions:,}")
        with col2:
            st.metric("🚨 Fraud Detected", f"{overall_fraud_count:,}")
        with col3:
            st.metric("📈 Fraud Rate", f"{fraud_rate:.2%}")
        with col4:
            st.metric("📊 Avg Fraud Probability", f"{avg_prob:.2%}")
        
        # Risk distribution
        st.markdown("### 🎯 Risk Distribution")
        
        # Categorize by risk level
        high_risk = sum(1 for r in all_results if r['fraud_probability'] > 0.7)
        medium_risk = sum(1 for r in all_results if 0.3 < r['fraud_probability'] <= 0.7)
        low_risk = sum(1 for r in all_results if r['fraud_probability'] <= 0.3)
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🔴 High Risk (>70%)", f"{high_risk:,}", f"{high_risk/total_transactions:.1%}")
        with col2:
            st.metric("🟡 Medium Risk (30-70%)", f"{medium_risk:,}", f"{medium_risk/total_transactions:.1%}")
        with col3:
            st.metric("🟢 Low Risk (<30%)", f"{low_risk:,}", f"{low_risk/total_transactions:.1%}")
        
        # Visualizations
        st.markdown("### 📈 Visualizations")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Fraud probability distribution
            probs = [r['fraud_probability'] for r in all_results]
            fig = px.histogram(
                x=probs,
                nbins=50,
                title="Distribution of Fraud Probabilities",
                labels={'x': 'Fraud Probability', 'y': 'Count'},
                color_discrete_sequence=['steelblue']
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            # Risk level pie chart
            risk_data = {
                'Risk Level': ['High Risk', 'Medium Risk', 'Low Risk'],
                'Count': [high_risk, medium_risk, low_risk],
                'Color': ['#ff4444', '#ffaa00', '#44ff44']
            }
            
            fig = px.pie(
                values=risk_data['Count'],
                names=risk_data['Risk Level'],
                title="Risk Level Distribution",
                color_discrete_sequence=risk_data['Color']
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Detailed results (top fraud cases)
        if overall_fraud_count > 0:
            st.markdown("### 🚨 Top Fraud Cases")
            
            # Sort by fraud probability
            sorted_results = sorted(all_results, key=lambda x: x['fraud_probability'], reverse=True)
            fraud_cases = [r for r in sorted_results if r['is_fraud']]
            
            # Show top 10 fraud cases
            display_count = min(10, len(fraud_cases))
            fraud_df = pd.DataFrame([
                {
                    'Index': i+1,
                    'Fraud Probability': f"{case['fraud_probability']:.2%}",
                    'Status': '🚨 FRAUD' if case['is_fraud'] else '✅ LEGITIMATE'
                }
                for i, case in enumerate(fraud_cases[:display_count])
            ])
            
            st.dataframe(fraud_df, use_container_width=True)
        
        # Download results option
        if st.button("📥 Download Results as CSV"):
            results_df = pd.DataFrame([
                {
                    'Transaction_ID': i+1,
                    'Prediction': r['prediction'],
                    'Fraud_Probability': r['fraud_probability'],
                    'Is_Fraud': r['is_fraud'],
                    'Risk_Level': ('High' if r['fraud_probability'] > 0.7 
                                 else 'Medium' if r['fraud_probability'] > 0.3 
                                 else 'Low')
                }
                for i, r in enumerate(all_results)
            ])
            
            csv = results_df.to_csv(index=False)
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=f"fraud_analysis_results_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )

if __name__ == "__main__":
    main()