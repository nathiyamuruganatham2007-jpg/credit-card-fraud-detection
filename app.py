import streamlit as st
import pandas as pd
from xgboost import XGBClassifier

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳")

@st.cache_resource
def load_model():
    m = XGBClassifier()
    m.load_model("xgb_model.json")
    return m

@st.cache_data
def load_samples():
    return pd.read_csv("sample_transactions.csv")

model = load_model()
samples = load_samples()
FEATURES = [c for c in samples.columns if c != "Class"]

st.title("💳 Credit Card Fraud Detection")
st.caption("XGBoost model | Dataset: 284,807 transactions, only 0.17% fraud")

threshold = st.sidebar.slider("Fraud threshold", 0.05, 0.95, 0.50, 0.05)
st.sidebar.info("Lower threshold = more fraud caught (higher Recall) but more false alarms.")

tab1, tab2 = st.tabs(["Check one transaction", "Upload CSV (batch)"])

with tab1:
    idx = st.selectbox(
        "Select a sample transaction",
        samples.index,
        format_func=lambda i: f"Transaction #{i}  (Amount: {samples.loc[i, 'Amount']:.2f})",
    )
    row = samples.loc[[idx], FEATURES]
    st.write("**Transaction details**")
    st.dataframe(row[["Time", "Amount"]], hide_index=True)

    if st.button("Check transaction", type="primary"):
        prob = float(model.predict_proba(row)[0][1])
        st.progress(prob, text=f"Fraud probability: {prob * 100:.2f}%")
        if prob >= threshold:
            st.error("🚨 FRAUD detected")
        else:
            st.success("✅ Genuine transaction")
        actual = "Fraud" if samples.loc[idx, "Class"] == 1 else "Genuine"
        st.caption(f"Actual label (for demo): {actual}")

with tab2:
    st.write("Upload a CSV with columns: Time, V1 to V28, Amount")
    st.download_button(
        "Download sample CSV",
        samples.drop(columns=["Class"]).to_csv(index=False),
        file_name="sample_input.csv",
    )
    file = st.file_uploader("Upload CSV", type="csv")
    if file is not None:
        data = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            probs = model.predict_proba(data[FEATURES])[:, 1]
            data["Fraud_Probability"] = probs.round(4)
            data["Prediction"] = ["FRAUD" if p >= threshold else "GENUINE" for p in probs]
            st.metric("Fraud transactions found", int((probs >= threshold).sum()))
            st.dataframe(data)
