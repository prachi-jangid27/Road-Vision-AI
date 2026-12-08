import av
import cv2
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from ultralytics import YOLO

st.set_page_config(page_title="Realtime Detection", page_icon="📹", layout="wide")

@st.cache_resource
def load_model():
    return YOLO("models/YOLOv8_Small_RDD.pt")

model = load_model()

st.title("📹 Realtime Detection")
st.divider()

left, right = st.columns([1, 2], gap="large")

with left:
    with st.container(border=True):
        st.markdown("#### Settings")
        conf = st.slider("Confidence Threshold", 0.05, 1.0, 0.30, 0.05)
        st.caption("Click **START** on the right to turn on the camera.")

def process_frame(frame: av.VideoFrame) -> av.VideoFrame:
    img = frame.to_ndarray(format="bgr24")
    h, w = img.shape[:2]
    results = model.predict(cv2.resize(img, (640, 640)), conf=conf, verbose=False)
    output = cv2.resize(results[0].plot(), (w, h))
    return av.VideoFrame.from_ndarray(output, format="bgr24")

with right:
    with st.container(border=True):
        webrtc_streamer(
            key="road-damage-live",
            mode=WebRtcMode.SENDRECV,
            video_frame_callback=process_frame,
            rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )