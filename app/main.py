import os
import sys

# Ensure root project directory is in Python path for Streamlit execution
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import streamlit as st
from PIL import Image
import pandas as pd
from app.inference import DefectPredictor

st.set_page_config(
    page_title="AI Manufacturing Quality Portal",
    page_icon="🏭",
    layout="wide"
)

st.title("🏭 AI-Powered Manufacturing Quality & Defect Analytics")
st.markdown("""
**Automated Steel Surface Defect Classification & Quality Action Portal**  
Upload a steel surface image to perform real-time AI classification and receive automated operational recommendations.
""")

st.sidebar.header("⚙️ Model Configuration")
model_choice = st.sidebar.selectbox("Select Model Architecture", ["Transfer Learning (ResNet18)", "Custom CNN Baseline"])
model_type = "transfer" if "Transfer" in model_choice else "baseline"

@st.cache_resource
def load_predictor(m_type):
    return DefectPredictor(model_type=m_type)

predictor = load_predictor(model_type)

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📸 Upload Surface Inspection Image")
    uploaded_file = st.file_uploader("Choose a surface image (BMP, JPG, PNG)...", type=["bmp", "jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Surface Image", use_container_width=True)

with col2:
    st.subheader("🔍 AI Prediction & Business Impact")
    
    if uploaded_file is not None:
        with st.spinner("Analyzing surface texture with Deep Learning..."):
            result = predictor.predict(image)

        defect_name = result["defect_type"].replace("_", " ").title()
        confidence = result["confidence"] * 100
        severity = result["severity"]
        
        st.success(f"**Predicted Defect:** {defect_name}")
        st.metric("Model Confidence", f"{confidence:.2f}%")
        
        st.write("---")
        st.subheader("📋 Recommended Operational Action")
        
        st.info(f"**Severity Level:** {severity}\n\n**Action Required:** {result['action']}\n\n**Financial Impact Risk:** {result['cost_impact']}")
        
        with st.expander("Detailed Probability Distribution"):
            prob_df = pd.DataFrame(
                list(result["all_probabilities"].items()),
                columns=["Defect Class", "Probability"]
            ).sort_values(by="Probability", ascending=False)
            st.dataframe(prob_df, use_container_width=True)
    else:
        st.info("Please upload a steel surface image to view AI inspection results.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Database & BI Links")
st.sidebar.markdown("- **PostgreSQL Tables:** Production, Defects, Costs")
st.sidebar.markdown("- **Power BI Dashboard:** Embedded via DirectQuery / Direct Connection")
