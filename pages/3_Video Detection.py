import os
import tempfile
import cv2
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Video Detection", page_icon="🎥", layout="wide")

@st.cache_resource
def load_model():
    return YOLO("models/YOLOv8_Small_RDD.pt")

model = load_model()

st.title("🎥 Video Detection")
st.divider()

left, right = st.columns([1, 2], gap="large")

with left:
    with st.form("video_form"):
        st.markdown("#### Settings")
        uploaded_video = st.file_uploader("Upload Road Video", type=["mp4", "mov", "avi"])
        conf = st.slider("Confidence Threshold", 0.05, 1.0, 0.30, 0.05)
        submit = st.form_submit_button("Submit & Process", type="primary", use_container_width=True)

with right:
    if submit and uploaded_video:
        in_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        in_file.write(uploaded_video.read())
        in_file.close()

        cap = cv2.VideoCapture(in_file.name)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        out_path = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
        out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

        bar = st.progress(0)
        status = st.empty()
        count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model.predict(cv2.resize(frame, (640, 640)), conf=conf, verbose=False)
            out.write(cv2.resize(results[0].plot(), (w, h)))
            count += 1
            if total > 0:
                bar.progress(min(count / total, 1.0))
                status.text(f"Processing frame {count} / {total}")

        cap.release()
        out.release()
        os.remove(in_file.name)
        status.success("Processing complete!")

        with open(out_path, "rb") as f:
            st.download_button("⬇️ Download Processed Video", f.read(), "detected_video.mp4", "video/mp4", type="primary", use_container_width=True)
    elif submit:
        st.warning("Please upload a video first.")
    else:
        st.info("Upload a video on the left and click **Submit & Process**.")