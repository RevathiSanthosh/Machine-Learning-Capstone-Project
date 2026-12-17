import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shopper Purchase Predictor", page_icon="🛒")

MONTHS = {'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'June': 6,
          'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12}


@st.cache_resource
def load_model():
    return joblib.load("best_model_selected_features.joblib")   # saved in notebook Section 6


bundle = load_model()
model, features = bundle["model"], bundle["features"]

st.title("🛒 Online Shopper Purchase Predictor")
st.write("Will this browsing session end in a purchase?")
st.caption(f"The model uses the top {len(features)} features chosen by SelectKBest (ANOVA F-score).")

# ---- Inputs: ONLY the 10 features selected by SelectKBest ----------------------------
# Administrative, Administrative_Duration, ProductRelated, ProductRelated_Duration,
# BounceRates, ExitRates, PageValues, Month, VisitorType_Returning_Visitor, TrafficType_2
c1, c2 = st.columns(2)
with c1:
    st.subheader("Page activity")
    administrative = st.number_input("Administrative pages", 0, 100, 2)
    administrative_duration = st.number_input("Administrative duration (s)", 0.0, 10000.0, 80.0)
    product_related = st.number_input("Product-related pages", 0, 1000, 30)
    product_duration = st.number_input("Product-related duration (s)", 0.0, 100000.0, 1200.0)
with c2:
    st.subheader("Session quality & context")
    page_value = st.number_input("Page value", 0.0, 500.0, 22.5)
    bounce = st.number_input("Bounce rate", 0.0, 1.0, 0.01, step=0.01)
    exit_rate = st.number_input("Exit rate", 0.0, 1.0, 0.03, step=0.01)
    month = st.selectbox("Month", list(MONTHS), index=10)
    returning = st.checkbox("Returning visitor", value=True)
    traffic_2 = st.checkbox("Traffic type 2")

if st.button("Predict", type="primary"):
    # 1. build ONE row using the same column names as the training data
    row = {
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_duration,
        "BounceRates": bounce,
        "ExitRates": exit_rate,
        "PageValues": page_value,
        "Month": MONTHS[month],
        "VisitorType_Returning_Visitor": int(returning),
        "TrafficType_2": int(traffic_2),
    }
    # 2. keep the model's features, in the exact training order
    X = pd.DataFrame([row]).reindex(columns=features, fill_value=0).astype(float)

    # 3. predict
    prob = model.predict_proba(X)[0, 1]
    st.metric("Purchase probability", f"{prob:.1%}")
    st.progress(float(prob))
    if prob >= 0.5:
        st.success("Likely to PURCHASE ✅")
    else:
        st.info("Unlikely to purchase ❌")

with st.expander("Features used by the model"):
    st.write(features)
