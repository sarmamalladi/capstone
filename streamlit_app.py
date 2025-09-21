import sys
import asyncio

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import plotly.graph_objects as go

# Configure page
st.set_page_config(
    page_title="AI Face Authenticity Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main { padding-top: 1rem; }
    .stAlert { margin-top: 1rem; }
    .upload-text { text-align: center; color: #666; font-size: 18px; margin: 20px 0; }
    .result-container { border: 2px solid #ddd; border-radius: 10px; padding: 20px; margin: 20px 0; background-color: #f9f9f9; }
    .real-result { border-color: #28a745; background-color: #d4edda; }
    .fake-result { border-color: #dc3545; background-color: #f8d7da; }
</style>
""", unsafe_allow_html=True)

class FaceFakeDetectorApp:
    def __init__(self):
        self.model = None
        self.img_size = (299, 299)

    @st.cache_resource
    def load_model(_self, model_path='fake_face_detector_xception.h5'):
        try:
            model = tf.keras.models.load_model(model_path)
            return model
        except Exception as e:
            st.error(f"Error loading model: {str(e)}")
            return None

    def preprocess_image(self, image):
        img_array = np.array(image)
        img_resized = cv2.resize(img_array, self.img_size)
        img_normalized = img_resized.astype(np.float32) / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        return img_batch

    def predict_image(self, image):
        if self.model is None:
            return None, None
        processed_img = self.preprocess_image(image)
        with st.spinner('Analyzing image...'):
            prediction = self.model.predict(processed_img, verbose=0)[0][0]
        if prediction > 0.5:
            return "Fake", prediction * 100
        else:
            return "Real", (1 - prediction) * 100

    def create_confidence_chart(self, confidence, result):
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=confidence,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': f"Confidence: {result}"},
            delta={'reference': 50},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "green" if result == "Real" else "red"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 100], 'color': "gray"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
        return fig

    def display_analysis_tips(self):
        with st.expander("ℹ️ How to use this detector"):
            st.markdown("""
            ### Tips for best results:
            - Use clear, high-resolution images
            - Ensure the face is well-lit
            - JPG, JPEG, PNG formats supported
            - Works best with one face per image
            """)

    def run(self):
        st.title("🔍 AI Face Authenticity Detector")
        st.markdown("### Upload an image to detect if it is real or AI-generated")

        with st.sidebar:
            st.header("Settings")
            st.selectbox("Detection Model", ["Xception CNN"], index=0)
            if st.button("🔄 Load/Reload Model"):
                with st.spinner("Loading model..."):
                    self.model = self.load_model()
                    if self.model:
                        st.success("✅ Model loaded successfully!")
                    else:
                        st.error("❌ Failed to load model")
            self.display_analysis_tips()

        col1, col2 = st.columns([1, 1])
        with col1:
            st.subheader("📤 Upload Image")
            uploaded_file = st.file_uploader("Choose an image file", type=['jpg', 'jpeg', 'png'])
            if uploaded_file is not None:
                image = Image.open(uploaded_file).convert("RGB")
                st.image(image, caption="Uploaded Image", use_container_width=True)
                st.info(f"📊 Image Info: {image.size[0]}×{image.size[1]} pixels")

        with col2:
            st.subheader("🎯 Detection Results")
            if uploaded_file is not None:
                if self.model is None:
                    with st.spinner("Loading model..."):
                        self.model = self.load_model()
                if self.model is not None:
                    result, confidence = self.predict_image(image)
                    if result is not None:
                        if result == "Real":
                            st.success("✅ REAL FACE DETECTED")
                        else:
                            st.error("⚠️ FAKE FACE DETECTED")
                        st.markdown(f"**Confidence:** {confidence:.2f}%")

                        fig = self.create_confidence_chart(confidence, result)
                        st.plotly_chart(fig, use_container_width=True)

                        st.subheader("📊 Detailed Analysis")
                        real_prob = (100 - confidence) if result == "Fake" else confidence
                        fake_prob = confidence if result == "Fake" else (100 - confidence)

                        st.markdown("**Probability Breakdown:**")
                        st.progress(float(real_prob) / 100)
                        st.write(f"Real: {real_prob:.2f}%")
                        st.progress(float(fake_prob) / 100)
                        st.write(f"Fake: {fake_prob:.2f}%")

                        st.subheader("🔍 Interpretation")
                        if confidence > 90:
                            st.write("🔴 **High Confidence**")
                        elif confidence > 70:
                            st.write("🟡 **Medium Confidence**")
                        else:
                            st.write("🟢 **Low Confidence**")
                else:
                    st.error("❌ Model not loaded.")
            else:
                st.info("👆 Please upload an image to start detection")

        st.markdown("---")
        with st.expander("🔧 Advanced Features (Coming Soon)"):
            st.info("Batch processing, video analysis, forensic tools, APIs")

if __name__ == "__main__":
    app = FaceFakeDetectorApp()
    app.run()
