import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# Page config
st.set_page_config(
    page_title="💧 Water Potability Prediction",
    page_icon="💧",
    layout="wide"
)

# Title
st.title("💧 Water Potability Prediction")
st.subheader("Developed and Styled by **Ali Imran**")
st.write("Adjust the parameters below and instantly see the water potability prediction.")

# Load model and features
@st.cache_resource
def load_model():
    return joblib.load('water_potability_model1.joblib')

@st.cache_data
def load_features():
    with open('feature_columns1.json', 'r') as f:
        return json.load(f)

model = load_model()
feature_columns = load_features()

# ========= Input Section =========
st.header("⚙️ Enter Water Quality Parameters")
st.write("Provide the water test values below:")

inputs = {}

# Group inputs into sections
with st.container():
    st.markdown("#### 💧 Basic Properties")
    col1, col2, col3 = st.columns(3)
    with col1:
        inputs['ph'] = st.number_input("pH", 0.0, 14.0, 7.0, step=0.1)
        inputs['Hardness'] = st.number_input("Hardness (mg/L)", 0.0, 400.0, 200.0)
    with col2:
        inputs['Solids'] = st.number_input("Solids (ppm)", 0.0, 50000.0, 20000.0)
        inputs['Turbidity'] = st.number_input("Turbidity (NTU)", 0.0, 10.0, 5.0)
    with col3:
        inputs['Conductivity'] = st.number_input("Conductivity (μS/cm)", 0.0, 1000.0, 500.0)

with st.container():
    st.markdown("#### 🧪 Chemical Properties")
    col4, col5, col6 = st.columns(3)
    with col4:
        inputs['Chloramines'] = st.number_input("Chloramines (ppm)", 0.0, 15.0, 7.0)
    with col5:
        inputs['Sulfate'] = st.number_input("Sulfate (mg/L)", 0.0, 500.0, 300.0)
    with col6:
        inputs['Organic_carbon'] = st.number_input("Organic Carbon (ppm)", 0.0, 30.0, 15.0)

with st.container():
    st.markdown("#### 🧴 Other Parameters")
    inputs['Trihalomethanes'] = st.number_input("Trihalomethanes (μg/L)", 0.0, 150.0, 80.0)

df = pd.DataFrame([inputs], columns=feature_columns)

# Show input
st.markdown("---")
st.subheader("📊 Entered Water Quality Parameters")
st.dataframe(df, use_container_width=True)

# ========= Prediction =========
prediction = model.predict(df)
prediction_proba = model.predict_proba(df)

st.markdown("---")
st.header("🔮 Prediction Result")

if int(prediction[0]) == 1:
    st.success("✅ Water is **Safe for Drinking** (Potable)")
else:
    st.error("🚫 Water is **Not Safe for Drinking** (Not Potable)")

# ========= Probabilities =========
st.subheader("📈 Prediction Probability")

colA, colB = st.columns(2)
with colA:
    st.metric("Not Potable", f"{prediction_proba[0][0]*100:.2f}%")
    st.progress(float(prediction_proba[0][0]))
with colB:
    st.metric("Potable", f"{prediction_proba[0][1]*100:.2f}%")
    st.progress(float(prediction_proba[0][1]))

# ========= About =========
st.markdown("---")
st.markdown("""
### ℹ️ About This App  
This app predicts **water potability** using a trained **Logistic Regression model**.  

- 🚫 **Not Potable (0):** Water is not safe for drinking  
- ✅ **Potable (1):** Water is safe for drinking  
""")
