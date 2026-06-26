import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Set page configuration
st.set_page_config(
    page_title="FinSafe | Fraud Detection Hub",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&family=Space+Grotesk:wght@400;700&display=swap');
    
    /* Font styles */
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    /* Title Gradient */
    .title-container {
        padding: 1.5rem 0rem;
        margin-bottom: 1.5rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .title-text {
        background: linear-gradient(135deg, #FF4B4B, #FF8F00);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 2.8rem;
        margin: 0;
    }
    
    .subtitle-text {
        font-size: 1.1rem;
        color: #888888;
        margin-top: 0.5rem;
    }
    
    /* Cards styling */
    .metric-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 12px;
        padding: 20px;
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 10px 20px rgba(0,0,0,0.2);
    }
    
    .metric-val {
        font-size: 2.2rem;
        font-weight: 800;
        color: #FF8F00;
        margin-bottom: 5px;
    }
    
    .metric-lbl {
        font-size: 0.9rem;
        color: #aaaaaa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Highlight Cards */
    .fraud-alert {
        background: linear-gradient(135deg, #e53935, #b71c1c);
        border-radius: 12px;
        padding: 25px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(183, 28, 28, 0.3);
        font-size: 1.3rem;
        font-weight: bold;
    }
    
    .legit-alert {
        background: linear-gradient(135deg, #43a047, #1b5e20);
        border-radius: 12px;
        padding: 25px;
        color: white;
        text-align: center;
        box-shadow: 0 10px 30px rgba(27, 94, 32, 0.3);
        font-size: 1.3rem;
        font-weight: bold;
    }
    
    /* Info Panel */
    .info-panel {
        background: rgba(255, 255, 255, 0.03);
        border-radius: 12px;
        border-left: 5px solid #FF8F00;
        padding: 15px;
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# ----------------- SESSION STATE & SAMPLES -----------------

SAMPLES = {
    "Legitimate: Standard Payment": {
        "step": 1,
        "type": "PAYMENT",
        "amount": 9839.64,
        "oldbalanceOrg": 170136.0,
        "newbalanceOrig": 160296.36,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "is_fraud": 0
    },
    "Legitimate: Balance Transfer": {
        "step": 12,
        "type": "CASH_IN",
        "amount": 150000.0,
        "oldbalanceOrg": 1000.0,
        "newbalanceOrig": 151000.0,
        "oldbalanceDest": 300000.0,
        "newbalanceDest": 150000.0,
        "is_fraud": 0
    },
    "Fraudulent: Emptying Account (Transfer)": {
        "step": 1,
        "type": "TRANSFER",
        "amount": 181.0,
        "oldbalanceOrg": 181.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "is_fraud": 1
    },
    "Fraudulent: Emptying Account (Cash Out)": {
        "step": 1,
        "type": "CASH_OUT",
        "amount": 181.0,
        "oldbalanceOrg": 181.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 21182.0,
        "newbalanceDest": 0.0,
        "is_fraud": 1
    },
    "Fraudulent: High Value Drain": {
        "step": 1,
        "type": "TRANSFER",
        "amount": 2806.0,
        "oldbalanceOrg": 2806.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "is_fraud": 1
    }
}

# Check if selected scenario has changed to trigger an update
if "last_scenario" not in st.session_state:
    st.session_state.last_scenario = "Custom Input (Manual)"

# Initial values
for k, v in [("step", 1), ("type", "PAYMENT"), ("amount", 1000.0), 
             ("oldbalanceOrg", 5000.0), ("newbalanceOrig", 4000.0), 
             ("oldbalanceDest", 0.0), ("newbalanceDest", 1000.0)]:
    if k not in st.session_state:
        st.session_state[k] = v

# Load the model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = None
try:
    model = load_model()
except FileNotFoundError:
    st.error("⚠️ `model.pkl` not found. Please train and save the model first.")
    st.info("Run `python train_model.py` in your terminal to generate the model artifact.")
    st.stop()

# ----------------- SIDEBAR: SAMPLE SELECTION -----------------

st.sidebar.image("https://img.icons8.com/nolan/96/shield.png", width=70)
st.sidebar.markdown("### **FinSafe Control Panel**")
st.sidebar.markdown("Easily evaluate transactions using the classifier trained on **6.3M transactions**.")

selected_scenario = st.sidebar.selectbox(
    "Load Scenario / Sample:",
    ["Custom Input (Manual)"] + list(SAMPLES.keys()),
    index=0
)

# Update inputs if a sample is selected and has changed
if selected_scenario != st.session_state.last_scenario:
    if selected_scenario != "Custom Input (Manual)":
        sample = SAMPLES[selected_scenario]
        for key in sample:
            if key != "is_fraud":
                st.session_state[key] = sample[key]
    st.session_state.last_scenario = selected_scenario

# Reset Button
if st.sidebar.button("🔄 Reset Fields"):
    st.session_state.step = 1
    st.session_state.type = "PAYMENT"
    st.session_state.amount = 1000.0
    st.session_state.oldbalanceOrg = 5000.0
    st.session_state.newbalanceOrig = 4000.0
    st.session_state.oldbalanceDest = 0.0
    st.session_state.newbalanceDest = 1000.0
    st.session_state.last_scenario = "Custom Input (Manual)"
    st.rerun()

# ----------------- MAIN TITLE -----------------

st.markdown("""
<div class="title-container">
    <h1 class="title-text">🛡️ FinSafe AI</h1>
    <div class="subtitle-text">Real-time Financial Fraud Detection Portal for Recruiters</div>
</div>
""", unsafe_allow_html=True)

# ----------------- TABS -----------------

tab1, tab2, tab3 = st.tabs(["🔍 Interactive Predictor", "📊 Model Metrics", "📁 Dataset Insights"])

with tab1:
    st.markdown("### Transaction Parameters")
    st.write("Modify the inputs below or load a scenario from the sidebar to test.")
    
    # Inputs Grid
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("##### 🕒 Simulation Step & Type")
        step = st.number_input(
            "Step (Hour of Month)", 
            min_value=1, 
            max_value=744, 
            key="step", 
            help="1 step represents 1 hour. Total simulation is 744 hours (30 days)."
        )
        
        type_options = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
        selected_type = st.selectbox(
            "Transaction Type", 
            options=type_options, 
            key="type"
        )
        
        amount = st.number_input(
            "Transaction Amount ($)", 
            min_value=0.0, 
            key="amount", 
            format="%.2f"
        )

    with col2:
        st.markdown("##### 👤 Originator (Sender) Balance")
        oldbalanceOrg = st.number_input(
            "Initial Balance ($)", 
            min_value=0.0, 
            key="oldbalanceOrg", 
            format="%.2f"
        )
        
        newbalanceOrig = st.number_input(
            "New Balance ($)", 
            min_value=0.0, 
            key="newbalanceOrig", 
            format="%.2f"
        )
        
        # Calculate discrepancies to help user verify values
        bal_change_org = oldbalanceOrg - amount
        discrepancy_org = abs(newbalanceOrig - bal_change_org)
        if discrepancy_org > 0.01:
            st.caption(f"⚠️ Bal Change Discrepancy: ${discrepancy_org:.2f}")

    with col3:
        st.markdown("##### 👥 Destination (Receiver) Balance")
        oldbalanceDest = st.number_input(
            "Initial Balance ($)", 
            min_value=0.0, 
            key="oldbalanceDest", 
            format="%.2f"
        )
        
        newbalanceDest = st.number_input(
            "New Balance ($)", 
            min_value=0.0, 
            key="newbalanceDest", 
            format="%.2f"
        )
        
        bal_change_dest = oldbalanceDest + amount
        discrepancy_dest = abs(newbalanceDest - bal_change_dest)
        if discrepancy_dest > 0.01:
            st.caption(f"⚠️ Bal Change Discrepancy: ${discrepancy_dest:.2f}")

    # Run Prediction
    st.markdown("---")
    
    # Predict button centered or full width
    if st.button("🚀 Evaluate Transaction", type="primary", use_container_width=True):
        # Convert type to matches LabelEncoder
        type_mapping = {'CASH_IN': 0, 'CASH_OUT': 1, 'DEBIT': 2, 'PAYMENT': 3, 'TRANSFER': 4}
        type_encoded = type_mapping[selected_type]
        
        # Build features DataFrame with correct feature names order
        features_df = pd.DataFrame([{
            'step': step,
            'type': type_encoded,
            'amount': amount,
            'oldbalanceOrg': oldbalanceOrg,
            'newbalanceOrig': newbalanceOrig,
            'oldbalanceDest': oldbalanceDest,
            'newbalanceDest': newbalanceDest
        }])
        
        # Prediction
        pred = model.predict(features_df)[0]
        prob = model.predict_proba(features_df)[0]
        
        col_res1, col_res2 = st.columns([2, 1])
        
        with col_res1:
            if pred == 1:
                st.markdown(f"""
                <div class="fraud-alert">
                    ⚠️ ALERT: HIGH FRAUD RISK DETECTED<br>
                    <span style="font-size: 1rem; font-weight: normal;">
                        This transaction matches patterns associated with unauthorized transfers or cash-outs.
                    </span>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="legit-alert">
                    ✅ TRANSACTION APPROVED (LEGITIMATE)<br>
                    <span style="font-size: 1rem; font-weight: normal;">
                        No suspicious activity detected. Transaction checks out successfully.
                    </span>
                </div>
                """, unsafe_allow_html=True)
                
        with col_res2:
            fraud_prob = prob[1] * 100
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-lbl">Confidence of Fraud</div>
                <div class="metric-val" style="color: {'#e53935' if pred == 1 else '#43a047'};">
                    {fraud_prob:.1f}%
                </div>
                <div class="metric-lbl">Decision Path Complete</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Explanatory Notes
        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("ℹ️ How did the model decide?"):
            st.write("""
                The underlying model is a **Decision Tree Classifier** with a maximum depth of 10. 
                Decision Trees work by splitting the transaction dataset on critical threshold values.
                For financial fraud detection, key split criteria typically include:
                1. **Transaction Type**: Transfer and Cash-Out transactions are significantly more likely to be fraud.
                2. **Originator Balance Discrepancies**: Fraudsters often empty the entire originator account, leaving the `newbalanceOrig` at exactly 0, even for very large transaction amounts.
                3. **Destination Balance Discrepancies**: Many fraud transactions show money transfers to destination accounts that do not show corresponding balance updates (`newbalanceDest` remains 0 or doesn't match original + amount).
            """)

with tab2:
    st.markdown("### 📊 Model Performance Metrics")
    st.write("The Decision Tree Classifier model was evaluated on a test set (30% split) of the Paysim transaction database.")
    
    # Metrics Cards
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-val">99.97%</div>
            <div class="metric-lbl">Overall Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-val">96.3%</div>
            <div class="metric-lbl">Fraud Precision</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-val">75.5%</div>
            <div class="metric-lbl">Fraud Recall</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col4:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-val">84.6%</div>
            <div class="metric-lbl">F1-Score</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    # Performance Breakdown
    col_mat1, col_mat2 = st.columns([1, 1])
    
    with col_mat1:
        st.markdown("##### 📌 Confusion Matrix")
        
        # HTML Table Matrix
        st.markdown("""
        <table style="width:100%; border-collapse: collapse; text-align: center; border-radius: 8px; overflow: hidden;">
          <tr style="background-color: rgba(255,255,255,0.05); font-weight: bold;">
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1);">Actual / Predicted</td>
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1); color: #43a047;">Predicted Legit</td>
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1); color: #e53935;">Predicted Fraud</td>
          </tr>
          <tr>
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1); font-weight: bold; background-color: rgba(255,255,255,0.02);">Actual Legit</td>
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1); background-color: rgba(67, 160, 71, 0.1); color: #a5d6a7;"><b>1,906,281</b><br>(True Negative)</td>
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1); background-color: rgba(229, 57, 53, 0.02); color: #ef9a9a;"><b>70</b><br>(False Positive)</td>
          </tr>
          <tr>
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1); font-weight: bold; background-color: rgba(255,255,255,0.02);">Actual Fraud</td>
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1); background-color: rgba(229, 57, 53, 0.02); color: #ef9a9a;"><b>597</b><br>(False Negative)</td>
            <td style="padding: 12px; border: 1px solid rgba(255,255,255,0.1); background-color: rgba(229, 57, 53, 0.2); color: #ff8a80;"><b>1,838</b><br>(True Positive)</td>
          </tr>
        </table>
        """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        **Interpretation**:
        - **Precision (96.3%)**: If the model alerts a transaction as fraud, there is a **96.3% chance** it is indeed fraudulent. This keeps false alarms very low (only 70 false alarms out of 1.9M legitimate transactions).
        - **Recall (75.5%)**: The model successfully identifies **75.5%** of all actual fraud occurrences in the test set.
        """)
        
    with col_mat2:
        st.markdown("##### 📈 Matrix Visualization")
        # Generate heat map
        fig, ax = plt.subplots(figsize=(6, 4.2))
        fig.patch.set_facecolor('none')
        ax.set_facecolor('none')
        
        cm_data = np.array([[1906281, 70], [597, 1838]])
        sns.heatmap(
            cm_data, 
            annot=True, 
            fmt='d', 
            cmap='Oranges', 
            ax=ax, 
            cbar=False,
            xticklabels=['Legit', 'Fraud'], 
            yticklabels=['Legit', 'Fraud'],
            annot_kws={"size": 12, "weight": "bold"}
        )
        
        # Color label matching
        ax.tick_params(colors='#888888')
        ax.xaxis.label.set_color('#888888')
        ax.yaxis.label.set_color('#888888')
        ax.title.set_color('#888888')
        
        ax.set_xlabel('Predicted Label')
        ax.set_ylabel('True Label')
        ax.set_title('Seaborn Heatmap of Confusion Matrix')
        
        plt.tight_layout()
        st.pyplot(fig)

with tab3:
    st.markdown("### 📁 Dataset Overview")
    
    st.markdown("""
    <div class="info-panel">
        <strong>Dataset Source:</strong> PaySim synthetic financial simulation dataset.<br>
        <strong>Scale:</strong> 6,362,620 transactions.<br>
        <strong>Imbalance:</strong> Only 8,213 fraudulent transactions (approximately 0.13% of the total dataset).
    </div>
    """, unsafe_allow_html=True)
    
    st.write("""
    This extreme class imbalance is standard for financial fraud detection. The data includes five main types of transactions:
    
    1. **PAYMENT**: Customer paying for goods/services.
    2. **TRANSFER**: Customer sending money to another customer.
    3. **CASH_OUT**: Customer withdrawing cash.
    4. **CASH_IN**: Customer depositing cash.
    5. **DEBIT**: Customer debiting account.
    
    Interestingly, in this dataset, **fraud occurs ONLY in TRANSFER and CASH_OUT** transaction types.
    """)
    
    # Add transaction type info
    st.markdown("##### Transaction Type Distribution & Fraud Occurrences")
    
    type_dist = pd.DataFrame({
        "Type": ["CASH_OUT", "PAYMENT", "CASH_IN", "TRANSFER", "DEBIT"],
        "Count": [2237500, 2151495, 1399284, 532909, 41432],
        "Fraud Cases": [4116, 0, 0, 4097, 0]
    })
    
    st.dataframe(type_dist, use_container_width=True, hide_index=True)
    
    st.write("""
    *Note: Notice how 100% of fraud is concentrated inside CASH_OUT and TRANSFER. That's why the Decision Tree model heavily splits on the transaction type first!*
    """)
