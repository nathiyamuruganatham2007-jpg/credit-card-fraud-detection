import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb_lib
from xgboost import XGBClassifier

st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="wide")


@st.cache_resource
def load_model():
    m = XGBClassifier()
    m.load_model("xgb_model.json")
    return m


@st.cache_data
def load_samples():
    return pd.read_csv("sample_transactions.csv")


@st.cache_data
def load_scores():
    return pd.read_csv("test_scores.csv")


model = load_model()
samples = load_samples()
scores = load_scores()
FEATURES = [c for c in samples.columns if c != "Class"]


def metrics_at(th):
    y = scores["Class"].values
    pred = (scores["Prob"].values >= th).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return tp, fp, fn, tn, precision, recall, f1


# ---------------- Sidebar ----------------
st.sidebar.title("💳 Fraud Detection")
page = st.sidebar.radio(
    "Go to",
    ["🏠 Home", "🔍 Check Transaction", "📂 Batch Prediction",
     "📊 Model Performance", "📈 Data Insights", "ℹ️ About"],
)
st.sidebar.divider()
threshold = st.sidebar.slider("Fraud threshold", 0.05, 0.95, 0.50, 0.05)
st.sidebar.caption(
    "Lower threshold = more fraud caught (higher Recall) but more false alarms. "
    "Higher threshold = fewer false alarms but more fraud missed."
)

# ---------------- Home ----------------
if page == "🏠 Home":
    st.title("💳 Intelligent Credit Card Fraud Detection")
    st.write("A machine learning system that flags suspicious credit card transactions using **XGBoost**.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Transactions in dataset", "284,807")
    c2.metric("Fraud cases", "492")
    c3.metric("Fraud rate", "0.17%")
    c4.metric("Model used", "XGBoost")

    st.subheader("How it works")
    st.markdown(
        """
1. A transaction comes in (amount, time and 28 anonymised features).
2. The XGBoost model gives a **fraud probability** between 0% and 100%.
3. If the probability is above the **threshold** (set in the sidebar), the transaction is flagged as **FRAUD**.
4. The **Check Transaction** page also shows *which features pushed the decision*.
        """
    )
    st.info("Use the menu on the left to explore the app. Try **Check Transaction** first.")

# ---------------- Check Transaction ----------------
elif page == "🔍 Check Transaction":
    st.title("🔍 Check a Transaction")
    idx = st.selectbox(
        "Select a sample transaction",
        samples.index,
        format_func=lambda i: f"Transaction #{i}  |  Amount: {samples.loc[i, 'Amount']:.2f}",
    )
    row = samples.loc[[idx], FEATURES].copy()
    new_amount = st.number_input(
        "Amount (you can change it and see the effect)",
        min_value=0.0,
        value=float(row["Amount"].iloc[0]),
        step=10.0,
    )
    row["Amount"] = new_amount

    if st.button("Check transaction", type="primary"):
        prob = float(model.predict_proba(row)[0][1])
        if prob >= threshold:
            risk = "High"
        elif prob >= threshold / 2:
            risk = "Medium"
        else:
            risk = "Low"
        actual = "Fraud" if samples.loc[idx, "Class"] == 1 else "Genuine"

        c1, c2, c3 = st.columns(3)
        c1.metric("Fraud probability", f"{prob * 100:.2f}%")
        c2.metric("Risk level", risk)
        c3.metric("Original label (demo)", actual)
        st.progress(min(max(prob, 0.0), 1.0))

        if prob >= threshold:
            st.error("🚨 FRAUD detected. This transaction should be blocked or verified with the customer.")
        else:
            st.success("✅ Genuine transaction.")

        st.subheader("Why did the model decide this?")
        try:
            booster = model.get_booster()
            contrib = booster.predict(xgb_lib.DMatrix(row), pred_contribs=True)[0][:-1]
            contrib = pd.Series(contrib, index=FEATURES)
            top = contrib.reindex(contrib.abs().sort_values(ascending=False).head(8).index)
            st.bar_chart(top)
            st.caption("Positive bar = pushes towards FRAUD. Negative bar = pushes towards GENUINE.")
        except Exception:
            st.caption("Explanation is not available for this transaction.")

# ---------------- Batch Prediction ----------------
elif page == "📂 Batch Prediction":
    st.title("📂 Batch Prediction")
    st.write("Upload a CSV with columns: **Time, V1 to V28, Amount**.")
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
            flagged = int((probs >= threshold).sum())

            c1, c2, c3 = st.columns(3)
            c1.metric("Transactions checked", len(data))
            c2.metric("Flagged as fraud", flagged)
            c3.metric("Flagged %", f"{flagged / len(data) * 100:.1f}%")
            st.dataframe(data, use_container_width=True)
            st.download_button(
                "Download results", data.to_csv(index=False), file_name="fraud_predictions.csv"
            )

# ---------------- Model Performance ----------------
elif page == "📊 Model Performance":
    st.title("📊 Model Performance")

    st.subheader("Random Forest vs XGBoost (from notebook, threshold 0.5)")
    comp = pd.DataFrame(
        {
            "Model": ["Random Forest", "XGBoost"],
            "Precision": [0.971, 0.882],
            "Recall": [0.705, 0.789],
            "F1": [0.817, 0.833],
            "PR-AUC": [0.796, 0.820],
        }
    )
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.caption("XGBoost is used in this app because catching fraud (Recall) matters more than avoiding a false alarm.")

    st.subheader(f"XGBoost on the test set at threshold {threshold:.2f}")
    tp, fp, fn, tn, p, r, f = metrics_at(threshold)
    c1, c2, c3 = st.columns(3)
    c1.metric("Precision", f"{p:.3f}")
    c2.metric("Recall", f"{r:.3f}")
    c3.metric("F1-score", f"{f:.3f}")

    cm = pd.DataFrame(
        [[tn, fp], [fn, tp]],
        index=["Actual Genuine", "Actual Fraud"],
        columns=["Predicted Genuine", "Predicted Fraud"],
    )
    st.write("**Confusion matrix**")
    st.dataframe(cm, use_container_width=True)
    st.caption(f"{fn} fraud transactions missed, {fp} genuine transactions wrongly flagged.")

    st.subheader("Precision and Recall at different thresholds")
    rows = []
    for t in np.arange(0.05, 0.96, 0.05):
        _, _, _, _, pp, rr, ff = metrics_at(t)
        rows.append({"Threshold": round(float(t), 2), "Precision": pp, "Recall": rr, "F1": ff})
    st.line_chart(pd.DataFrame(rows).set_index("Threshold"))
    st.caption("When threshold goes up, Precision goes up but Recall comes down. The bank chooses the balance.")

    st.subheader("Top 10 important features")
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False).head(10)
    st.bar_chart(imp)

# ---------------- Data Insights ----------------
elif page == "📈 Data Insights":
    st.title("📈 Data Insights")

    st.subheader("1. Class imbalance")
    st.bar_chart(pd.Series({"Genuine": 284315, "Fraud": 492}))
    st.warning(
        "Only 0.17% of transactions are fraud. A model that says 'Genuine' every time would get "
        "99.8% accuracy and catch zero fraud. That is why we use Precision, Recall and PR-AUC, not accuracy."
    )

    st.subheader("2. Transaction amount (test set)")
    amt = scores.groupby("Class")["Amount"].agg(["count", "mean", "median", "max"]).round(2)
    amt.index = amt.index.map({0: "Genuine", 1: "Fraud"})
    st.dataframe(amt, use_container_width=True)

    st.subheader("3. Fraud transactions by hour of day (test set)")
    sc = scores.copy()
    sc["Hour"] = ((sc["Time"] / 3600) % 24).astype(int)
    hourly = sc[sc["Class"] == 1].groupby("Hour").size().reindex(range(24), fill_value=0)
    st.bar_chart(hourly)
    st.caption("Based on the small number of fraud cases in the test set, so treat it as a rough pattern.")

# ---------------- About ----------------
else:
    st.title("ℹ️ About this project")
    st.markdown(
        """
**Goal:** detect fraudulent credit card transactions automatically.

**Dataset:** 284,807 European card transactions, 492 frauds. Features V1 to V28 are anonymised (PCA) for privacy.

**Handling imbalance:** class weights (`class_weight` for Random Forest, `scale_pos_weight` for XGBoost).

**Algorithms**
- **Random Forest:** many decision trees vote, the majority wins.
- **XGBoost:** trees are built one after another, and each new tree fixes the mistakes of the previous ones.

**Metrics:** Precision, Recall, F1-score, PR-AUC and the confusion matrix.

**Tech stack:** Python, pandas, scikit-learn, XGBoost, Streamlit, GitHub.

**Limitations**
- Features are anonymised, so a real user cannot type their own transaction details.
- Only 95 frauds in the test set, so the numbers can change with a different split.
- This is a learning project, not a production banking system.
        """
    )
