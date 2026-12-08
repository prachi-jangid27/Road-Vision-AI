import streamlit as st

st.set_page_config(
    page_title="Road Vision AI",
    layout="wide"
)

st.markdown(
    """
    <div style="text-align: center; padding-top: 8rem;">
        <h1 style="font-size: 3.5rem; margin-bottom: 0.5rem;">Road Vision AI</h1>
        <p style="font-size: 1.2rem; color: #94a3b8;">
            AI-powered road damage and pothole detection using YOLOv8. Select a mode from the sidebar to begin.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)