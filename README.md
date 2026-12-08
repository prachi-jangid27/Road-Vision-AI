# Road Vision AI

An AI-powered web application for detecting road damage and potholes using **YOLOv8** and **Streamlit**.

## Features
- **Image Detection:** Upload road photos to detect defects and download the annotated image.
- **Video Detection:** Process dashcam or road inspection videos frame-by-frame and download the output.
- **Realtime Detection:** Live webcam detection directly in the browser using WebRTC.

## Application Flow
1. **Input:** Select a mode from the sidebar and upload an image, video, or start your webcam.
2. **Preprocessing:** OpenCV prepares and resizes each frame for the model.
3. **Detection:** The YOLOv8 model (`YOLOv8_Small_RDD.pt`) identifies road defects above your chosen confidence threshold.
4. **Output:** Annotated bounding boxes and class labels are displayed in real time and made available for download.

## Detected Defect Classes
- **D00:** Longitudinal Crack
- **D10:** Transverse Crack
- **D20:** Alligator Crack
- **D40:** Potholes

## Tech Stack
Python, PyTorch, Ultralytics YOLOv8, OpenCV, Streamlit, Streamlit-WebRTC

## How to Run Locally
```bash
# 1. Create and activate virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Start the app
streamlit run Home.py

## Project Structure

```text
road-vision-ai/
├── .streamlit/
│   └── config.toml             # Dark theme configuration
├── models/
│   └── YOLOv8_Small_RDD.pt     # Pretrained YOLOv8 road damage weights
├── pages/
│   ├── 1_Realtime Detection.py # Live webcam inference module
│   ├── 2_Image Detection.py    # Static image upload & detection module
│   └── 3_Video Detection.py    # Frame-by-frame video processing module
├── sample_utils/               # Helper utilities
├── training/                   # Dataset config and training notebooks
├── Home.py                     # Main landing page
├── packages.txt                # System dependencies for deployment
├── requirements.txt            # Python dependencies
└── README.md