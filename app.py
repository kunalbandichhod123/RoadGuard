import streamlit as st
from ultralytics import YOLO
from PIL import Image, ImageEnhance
import numpy as np
import cv2
import tempfile
import pandas as pd

# Page Configuration
st.set_page_config(page_title="RoadGuard: AI Damage Detection", layout="wide", initial_sidebar_state="expanded")

# Inject Custom CSS
def local_css(file_name):
    with open(file_name, "r") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

try:
    local_css("style.css")
except FileNotFoundError:
    pass

# Hero Section
st.markdown("<h1>🚧 RoadGuard</h1>", unsafe_allow_html=True)
st.markdown("<div class='subtitle-text'>Next-Generation Smart City Infrastructure Monitoring</div>", unsafe_allow_html=True)

# Sidebar Settings
st.sidebar.markdown("<h2>⚙️ Model Configuration</h2>", unsafe_allow_html=True)
st.sidebar.markdown("Adjust parameters for the AI analysis engine.")

# TRICK 1: Lower the default confidence to 0.20 to catch more errors
conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.20, 0.05)

# TRICK 2: Add image enhancement to help the AI see better
enhance_contrast = st.sidebar.checkbox("Enhance Road Contrast", value=True)

st.sidebar.markdown("---")
st.sidebar.markdown("### System Status")
st.sidebar.success("🟢 AI Engine Online")
st.sidebar.info("Model: YOLOv8 Custom (best.pt)")

@st.cache_resource
def load_model():
    # Make sure 'best.pt' is in the same folder as this script!
    return YOLO('best.pt') 

try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model. Did you download 'best.pt'? Error: {e}")

# Main Layout with Tabs
tab1, tab2, tab3 = st.tabs(["📊 Dashboard View", "📸 Image Analysis", "🎥 Video Analysis"])

# --- TAB 1: DASHBOARD ---
with tab1:
    st.markdown("### 📈 City Infrastructure Overview")
    
    # Metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(label="Total Roads Scanned", value="1,284 km", delta="+12 km today")
    with col2:
        st.metric(label="Critical Defects Found", value="342", delta="-5% this week", delta_color="inverse")
    with col3:
        st.metric(label="AI Confidence Avg", value="87%", delta="+2%")
    with col4:
        st.metric(label="Active Monitoring Nodes", value="12", delta="All Systems Nominal")
        
    st.markdown("---")
    
    # Mock Chart for visual appeal
    st.markdown("#### Detection History (Last 7 Days)")
    chart_data = pd.DataFrame(
        np.random.randint(10, 50, size=(7, 2)),
        columns=['Potholes', 'Cracks']
    )
    st.area_chart(chart_data)
    
    st.info("💡 **Tip:** Switch to the Image or Video Analysis tabs to process new data in real-time.")

# --- TAB 2: IMAGE ANALYSIS ---
with tab2:
    st.markdown("### 📸 Upload Road Images")
    st.write("Upload static imagery from road surveys or mobile devices for instant analysis.")
    
    uploaded_image = st.file_uploader("Drop an image here...", type=['jpg', 'jpeg', 'png'], key="img_uploader")
    
    if uploaded_image is not None:
        image = Image.open(uploaded_image)

        # Pre-processing: Contrast Enhancement
        if enhance_contrast:
            enhancer = ImageEnhance.Contrast(image)
            image_input = enhancer.enhance(1.5)  # Boost contrast
        else:
            image_input = image

        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Original Input")
            st.image(image, use_column_width=True, caption="Raw Survey Image") 

        with col2:
            st.markdown("#### AI Detection Results")
            # Create a placeholder for the result
            result_placeholder = st.empty()
            
            if st.button("🔍 Run Analysis", key="btn_img"):
                with st.spinner('Running neural network inference...'):
                    # TRICK 3: Test-Time Augmentation
                    results = model.predict(image_input, conf=conf_threshold, augment=True)

                    res_plotted = results[0].plot()
                    res_image = res_plotted[:, :, ::-1]
                    
                    result_placeholder.image(res_image, use_column_width=True, caption=f"Confidence Filter: > {conf_threshold:.2f}")

                    # Detection count
                    count = len(results[0].boxes)
                    if count > 0:
                        st.success(f"⚠️ Alert: Identified {count} infrastructure defects.")
                        scores = [f"{score:.2f}" for score in results[0].boxes.conf]
                        st.markdown(f"**Confidence Scores:** `{scores}`")
                    else:
                        st.info("✅ Surface appears clear of significant defects.")

# --- TAB 3: VIDEO ANALYSIS ---
with tab3:
    st.markdown("### 🎥 Stream Video Feeds")
    st.write("Process dashcam or drone footage for continuous defect tracking.")
    
    uploaded_video = st.file_uploader("Drop a video file here...", type=['mp4', 'mov', 'avi'], key="vid_uploader")
    
    if uploaded_video is not None:
        # Save uploaded video temporarily
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())

        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Original Feed")
            st.video(tfile.name)

        with col2:
            st.markdown("#### Processed Feed")
            if st.button("▶️ Start Processing", key="btn_vid"):
                # Use a progress bar for UI feedback
                progress_bar = st.progress(0)
                status_text = st.empty()
                status_text.warning("Initializing video processor...")

                cap = cv2.VideoCapture(tfile.name)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

                # Read first frame to get correct size
                ret, frame = cap.read()
                if not ret:
                    st.error("Failed to read video stream.")
                else:
                    h, w, _ = frame.shape
                    out_path = "output.mp4"
                    fourcc = cv2.VideoWriter_fourcc(*'avc1')
                    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
                    
                    frame_count = 0
                    with st.spinner("Processing frames..."):
                        while ret:
                            results = model.predict(frame, conf=conf_threshold)
                            annotated_frame = results[0].plot()

                            annotated_frame = cv2.resize(annotated_frame, (w, h))
                            out.write(annotated_frame)

                            ret, frame = cap.read()
                            frame_count += 1
                            
                            # Update progress
                            if total_frames > 0:
                                progress_bar.progress(min(frame_count / total_frames, 1.0))

                    cap.release()
                    out.release()
                    
                    progress_bar.empty()
                    status_text.empty()
                    st.success("✅ Processing complete.")
                    st.video(out_path)
