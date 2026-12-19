import os
import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd
from PIL import Image
from datetime import datetime

st.set_page_config(
    page_title="Brain Tumour Detection | MobileNetV2",
    page_icon="🧠",
    layout="wide"
)

with st.sidebar:
    st.title("🧠 Project Overview")
    st.markdown("""
    **Model:** Fine-Tuned MobileNetV2  
    **Input Size:** 224 × 224 RGB  
    **Classes:** Glioma, Meningioma, No Tumour, Pituitary  
    **Validation Accuracy:** 95.89%  
    **Test Accuracy:** 93.00%  
    """)
    st.divider()
    st.info(
        "**Medical Disclaimer:** This is an academic prototype for educational "
        "purposes only, not a clinically validated medical diagnosis system."
    )

st.title("🧠 Brain Tumour Detection Using MRI Images")
st.caption("Deep Learning Classification System Powered by Fine-Tuned MobileNetV2")

@st.cache_resource
def load_brain_model():
    if os.path.exists("brain_tumour_mobilenetv2.keras"):
        return tf.keras.models.load_model("brain_tumour_mobilenetv2.keras")
    return tf.keras.models.load_model("/content/drive/MyDrive/brain_tumour_mobilenetv2.keras")

model = load_brain_model()

class_names = ["glioma", "meningioma", "notumor", "pituitary"]
display_names = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumour",
    "pituitary": "Pituitary"
}
descriptions = {
    "glioma": "A tumour originating in the glial cells of the brain or spine.",
    "meningioma": "A tumour arising from the meninges (membranes surrounding the brain and spinal cord).",
    "notumor": "No abnormal tumour mass detected in the uploaded MRI scan.",
    "pituitary": "An abnormal growth developing in the pituitary gland at the base of the brain."
}

tab1, tab2, tab3 = st.tabs([
    "🔬 MRI Prediction",
    "📊 Dataset EDA Graphs",
    "⚙️ Model Architecture & Performance"
])

with tab1:
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.subheader("1. Upload Brain MRI Scan")
        uploaded_file = st.file_uploader(
            "Choose an MRI image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"]
        )
        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption=f"Uploaded: {uploaded_file.name}", use_container_width=True)
            st.caption(f"Original Resolution: {image.size[0]} × {image.size[1]} px")

    with col2:
        st.subheader("2. Classification Results")
        if uploaded_file is not None:
            if st.button("🚀 Analyze MRI Image", type="primary", use_container_width=True):
                with st.spinner("Analyzing MRI scan with MobileNetV2..."):
                    image_resized = image.resize((224, 224), Image.Resampling.BILINEAR)
                    image_array = np.array(image_resized, dtype=np.float32)
                    image_array = np.expand_dims(image_array, axis=0)

                    prediction = model.predict(image_array, verbose=0)[0]
                    pred_idx = int(np.argmax(prediction))
                    pred_key = class_names[pred_idx]
                    confidence = float(prediction[pred_idx]) * 100

                st.success("Analysis Complete!")
                m1, m2 = st.columns(2)
                m1.metric("Predicted Category", display_names[pred_key])
                m2.metric("Confidence Score", f"{confidence:.2f}%")
                st.info(f"**About this category:** {descriptions[pred_key]}")

                st.markdown("#### Class Probability Breakdown")
                prob_df = pd.DataFrame({
                    "Category": [display_names[c] for c in class_names],
                    "Confidence (%)": [round(float(prediction[i]) * 100, 2) for i in range(4)]
                }).set_index("Category")
                st.bar_chart(prob_df)

                report_text = (
                    f"BRAIN TUMOUR MRI CLASSIFICATION REPORT\n"
                    f"======================================\n"
                    f"Date/Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                    f"File Name: {uploaded_file.name}\n"
                    f"Predicted Category: {display_names[pred_key]}\n"
                    f"Confidence Score: {confidence:.2f}%\n\n"
                    f"All Category Probabilities:\n"
                    + "\n".join([f"- {display_names[c]}: {float(prediction[i])*100:.2f}%" for i, c in enumerate(class_names)])
                    + "\n\nDisclaimer: Educational prototype only. Not for clinical diagnosis."
                )
                st.download_button(
                    label="📄 Download Prediction Report (.txt)",
                    data=report_text,
                    file_name=f"MRI_Report_{display_names[pred_key]}.txt",
                    mime="text/plain"
                )
        else:
            st.info("👈 Upload an MRI image on the left and click **Analyze MRI Image** to see results.")

with tab2:
    st.subheader("Exploratory Data Analysis (Kaggle Brain MRI Dataset)")
    c1, c2 = st.columns(2)
    with c1:
        if os.path.exists("dashboard_assets/eda_bar.png"):
            st.image("dashboard_assets/eda_bar.png", caption="1. Image Count per Category", use_container_width=True)
        if os.path.exists("dashboard_assets/eda_box.png"):
            st.image("dashboard_assets/eda_box.png", caption="3. Brightness Distribution Across Classes", use_container_width=True)
    with c2:
        if os.path.exists("dashboard_assets/eda_hist.png"):
            st.image("dashboard_assets/eda_hist.png", caption="2. Grayscale Pixel Intensity Histogram", use_container_width=True)
        if os.path.exists("dashboard_assets/eda_scatter.png"):
            st.image("dashboard_assets/eda_scatter.png", caption="4. Original Image Width vs. Height", use_container_width=True)

with tab3:
    st.subheader("MobileNetV2 Model Architecture & Training Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Base Architecture", "MobileNetV2")
    k2.metric("Validation Accuracy", "95.89%")
    k3.metric("Test Accuracy", "93.00%")
    k4.metric("Output Classes", "4")

    col_arch, col_cm = st.columns([1, 1], gap="large")
    with col_arch:
        st.markdown("""
        #### Model Pipeline Summary
        * **Input Layer:** 224 × 224 × 3 RGB MRI scan
        * **Preprocessing Layer:** Native Keras Rescaling (`[-1, 1]`)
        * **Feature Extractor:** Pretrained MobileNetV2 (top 30 layers fine-tuned)
        * **Pooling & Regularization:** Global Average Pooling 2D + Dropout (0.3)
        * **Output Layer:** Dense (4 units, Softmax activation)
        * **Optimizer & Loss:** Adam optimizer with Sparse Categorical Crossentropy
        """)
    with col_cm:
        if os.path.exists("dashboard_assets/confusion_matrix.png"):
            st.image("dashboard_assets/confusion_matrix.png", caption="Test Dataset Confusion Matrix", use_container_width=True)
