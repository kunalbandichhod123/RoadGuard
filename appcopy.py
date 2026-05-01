import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Page Configuration
st.set_page_config(page_title="RoadGuard: AI Damage Detection", layout="wide")

# Title and Description
st.title("🚧 RoadGuard: Smart City Infrastructure Monitoring")
st.write("Upload an image of a road to detect potholes and cracks in real-time.")

# Sidebar for Model Settings
st.sidebar.header("Model Settings")
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)

# Load Model (Cached so it doesn't reload every time)
@st.cache_resource
def load_model():
    # IMPORTANT: Change 'yolov8n.pt' to 'best.pt' once you have the Pothole weights!
    return YOLO('best.pt') 

model = load_model()

# Image Uploader
uploaded_file = st.file_uploader("Choose an image...", type=['jpg', 'jpeg', 'png'])

if uploaded_file is not None:
    # 1. Read the image
    image = Image.open(uploaded_file)
    
    # 2. Create two columns for layout
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Original Image")
        st.image(image, use_column_width=True)

    # 3. Run Detection when button is clicked
    if st.button("Analyze Road Surface"):
        with st.spinner('Scanning for damage...'):
            # Run inference
            results = model.predict(image, conf=conf_threshold)
            
            # Plot results on the image
            res_plotted = results[0].plot()
            
            # Convert BGR to RGB (OpenCV uses BGR, Streamlit needs RGB)
            res_image = res_plotted[:, :, ::-1]

        with col2:
            st.header("AI Analysis Result")
            st.image(res_image, use_column_width=True, caption="Detected Potholes/Cracks")
            
        # Optional: Show detection stats
        st.success(f"Detection Complete! Found {len(results[0].boxes)} issues.")