from io import BytesIO
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="Image Detection", page_icon="📷", layout="wide")

@st.cache_resource
def load_model():
    return YOLO("models/YOLOv8_Small_RDD.pt")

model = load_model()

st.title("📷 Image Detection")
st.divider()

left, right = st.columns([1, 2], gap="large")

with left:
    with st.form("image_form"):
        st.markdown("#### Settings")
        uploaded_file = st.file_uploader("Upload Road Image", type=["png", "jpg", "jpeg"])
        conf = st.slider("Confidence Threshold", 0.05, 1.0, 0.30, 0.05)
        submit = st.form_submit_button("Submit & Detect", type="primary", use_container_width=True)

with right:
    if submit and uploaded_file:
        image = np.array(Image.open(uploaded_file).convert("RGB"))
        h, w = image.shape[:2]

        results = model.predict(cv2.resize(image, (640, 640)), conf=conf)
        output = cv2.resize(results[0].plot(), (w, h))

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Original**")
            st.image(image, width="stretch")
        with c2:
            st.markdown("**Detected**")
            st.image(output, width="stretch")

        buf = BytesIO()
        Image.fromarray(output).save(buf, format="PNG")
        st.download_button("⬇️ Download Result", buf.getvalue(), "detected_road.png", "image/png", type="primary", use_container_width=True)
    elif submit:
        st.warning("Please upload an image first.")
    else:
        st.info("Upload an image on the left and click **Submit & Detect**.")