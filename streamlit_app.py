import joblib
import numpy as np
import pandas as pd
import streamlit as st

from features import add_features  # لازم عشان joblib يعرف يرجّع الـ Pipeline

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")

FEATURE_COLS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
TEST_PR_AUC, TEST_RECALL, TEST_PRECISION = 0.8176, 0.7368, 0.9722

# ---------- التصميم: الصفحة كلها بيضا ----------
st.markdown("""
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"], [data-testid="stBottomBlockContainer"] {
    background-color: #ffffff !important;
}
[data-testid="stSidebar"] {
    background-color: #f8fafc !important;
    border-right: 1px solid #e2e8f0;
}
.stApp, .stApp p, .stApp label, .stApp h2, .stApp h3, [data-testid="stSidebar"] * {
    color: #0f172a;
}
div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 1rem 1.2rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
div[data-testid="stMetricLabel"] p {color: #64748b !important;}
[data-testid="stNumberInput"] input {
    background-color: #ffffff !important;
    color: #0f172a !important;
}
[data-testid="stFileUploaderDropzone"], [data-testid="stExpander"] {
    background-color: #f8fafc !important;
}
[data-testid="stFileUploaderDropzone"] button,
[data-testid="stFileUploader"] button {
    background-color: #ffffff !important;
    color: #1d4ed8 !important;
    border: 1px solid #bfdbfe !important;
}
[data-testid="stFileUploaderDropzone"] button *,
[data-testid="stFileUploader"] button * {
    color: #1d4ed8 !important;
    fill: #1d4ed8 !important;
}
[data-testid="stFileUploaderDropzone"] button:hover,
[data-testid="stFileUploader"] button:hover {
    background-color: #eff6ff !important;
    border-color: #2563eb !important;
}
.hero {
    background: #ffffff;
    border: 1px solid #dbeafe;
    border-left: 6px solid #2563eb;
    padding: 2rem 2.5rem;
    border-radius: 18px;
    margin-bottom: 1.5rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
}
.hero h1 {color: #1e3a8a !important; margin: 0; font-size: 2.2rem;}
.hero p {margin: .6rem 0 0 0; color: #475569 !important; font-size: 1.05rem;}
.badge {
    display: inline-block; padding: .25rem .7rem; border-radius: 999px;
    background: #eff6ff; color: #1d4ed8 !important; margin-right: .4rem;
    font-size: .85rem; font-weight: 600;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_bundle():
    return joblib.load("fraud_xgb_pipeline.joblib")


bundle = load_bundle()
model = bundle["model"]
THRESHOLD = bundle["threshold"]

with st.sidebar:
    st.header("Model")
    st.write("**Algorithm:** XGBoost (Pipeline)")
    st.write(f"**Decision threshold:** {THRESHOLD:.4f}")
    st.write("**Target recall (CV):** 80%")
    st.divider()
    st.caption("Test set: 56,746 transactions, 95 fraud cases.")

st.markdown("""
<div class="hero">
<h1>🛡️ Credit Card Fraud Detection</h1>
<p>XGBoost inside a full preprocessing pipeline, with a decision threshold chosen for an 80% recall target.</p>
<span class="badge">PR-AUC 0.82</span>
<span class="badge">Recall 74%</span>
<span class="badge">Precision 97%</span>
</div>
""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Test PR-AUC", f"{TEST_PR_AUC:.3f}")
c2.metric("Test Recall", f"{TEST_RECALL:.1%}")
c3.metric("Test Precision", f"{TEST_PRECISION:.1%}")
c4.metric("Threshold", f"{THRESHOLD:.3f}")

tab_csv, tab_single = st.tabs(["📂 Batch scoring (CSV)", "🔍 Single transaction"])

with tab_csv:
    file = st.file_uploader(
        "Upload transactions (same columns as creditcard.csv, the Class column is optional)",
        type="csv",
    )
    if file is not None:
        raw = pd.read_csv(file)
        missing = [c for c in FEATURE_COLS if c not in raw.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            proba = model.predict_proba(raw[FEATURE_COLS])[:, 1]
            flagged = proba >= THRESHOLD
            result = pd.DataFrame({
                "Fraud probability": proba,
                "Flagged": np.where(flagged, "🚨 FRAUD", "✅ Legit"),
            })

            m1, m2, m3 = st.columns(3)
            m1.metric("Transactions", f"{len(raw):,}")
            m2.metric("Flagged", f"{flagged.sum():,}")
            m3.metric("Flagged rate", f"{flagged.mean():.2%}")

            if "Class" in raw.columns:
                actual = raw["Class"].to_numpy() == 1
                m4, m5 = st.columns(2)
                m4.metric("Actual fraud", f"{actual.sum():,}")
                m5.metric("Fraud caught", f"{(actual & flagged).sum():,} of {actual.sum():,}")
                result.insert(0, "Actual", np.where(actual, "Fraud", "Legit"))

            st.dataframe(
                result,
                column_config={
                    "Fraud probability": st.column_config.ProgressColumn(
                        min_value=0.0, max_value=1.0, format="%.3f"
                    ),
                },
            )

with tab_single:
    col1, col2 = st.columns(2)
    time_val = col1.number_input("Time (seconds since first transaction)", value=0.0)
    amount_val = col2.number_input("Amount", min_value=0.0, value=100.0)

    with st.expander("V1 to V28 (PCA features, default = 0)"):
        v_cols = st.columns(4)
        v_values = {}
        for i in range(1, 29):
            v_values[f"V{i}"] = v_cols[(i - 1) % 4].number_input(
                f"V{i}", value=0.0, format="%.4f", key=f"v{i}"
            )

    if st.button("Check transaction", type="primary"):
        row = pd.DataFrame([{"Time": time_val, **v_values, "Amount": amount_val}])[FEATURE_COLS]
        p = float(model.predict_proba(row)[0, 1])
        st.progress(min(p, 1.0), text=f"Fraud probability: {p:.3f}")
        if p >= THRESHOLD:
            st.error("🚨 Flagged as FRAUD")
        else:
            st.success("✅ Legit transaction")
