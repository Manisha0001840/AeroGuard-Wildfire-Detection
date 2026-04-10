import streamlit as st
from ultralytics import YOLO
import PIL.Image
import pandas as pd
import numpy as np
import time

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="AeroGuard Intelligence | v1.5",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- 2. LOAD EXTERNAL STYLESHEET (High-Tech Theme) ---
try:
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    st.error("Missing style.css file! Please ensure it's in the same folder.")

# --- 3. ONBOARD MODEL LOADER (Caching for Performance) ---
@st.cache_resource
def load_yolo_model():
    """Loads the pre-trained YOLOv8-Nano model. Perfect for Edge AI simulation."""
    # This automatically downloads 'yolov8n.pt' (General model) for demonstration.
    return YOLO('yolov8n.pt')

model = load_yolo_model()

# --- HEADER SECTION ---
st.title("🛰️ AeroGuard: Planetary Monitoring System")
st.markdown("#### *Real-Time Wildfire Detection and Thermal Anomaly Intelligence via Edge AI*")
st.divider()

# --- MAIN DASHBOARD LAYOUT (2 Columns) ---
# Column 1: Live Feed Analysis (70% width)
# Column 2: Intelligence & Telemetry (30% width)
col_feed, col_intel = st.columns([7, 3], gap="large")

with col_feed:
    st.subheader("📡 Live Satellite Feed")
    # File Uploader Styled as a Data Ingestion Zone
    uploaded_file = st.file_uploader("📥 [DATA INGESTION] DROP SATELLITE/AERIAL IMAGERY HERE", type=['jpg', 'png', 'jpeg'])
    
    if uploaded_file:
        img = PIL.Image.open(uploaded_file)
        
        # Professional Status Update during Processing
        with st.status("Initializing Onboard AI...", expanded=False) as status:
            time.sleep(0.5)
            st.write("🛰️ Calibrating sensor input...")
            # Run Inference - Confidence Threshold set for Demo
            results = model.predict(img, conf=0.35)
            st.write("🔥 Analyzing thermal signatures...")
            processed_img = results[0].plot()
            st.write("✅ Intelligence report generated.")
            status.update(label="Analysis Complete!", state="complete")
        
        # Display Processed Feed (Draws boxes around general objects for demo)
        st.image(processed_img, caption="ONBOARD PROCESSOR VIEW: Annotated Intelligence Feed", use_container_width=True)
    else:
        st.info("System is ready. Awaiting telemetry data. Upload imagery to begin analysis.")

with col_intel:
    st.subheader("📊 System Telemetry")
    
    if uploaded_file:
        # Extract Intelligence Data from Results
        num_anomalies = len(results[0].boxes)
        # Convert inference time from ms to a nice format
        raw_latency = results[0].speed['inference']
        latency = f"{raw_latency:.1f}ms"
        
        # Display Metrics in Professional Cards
        # ISRO will care about Anomaly Count and Latency (System Efficiency)
        m1, m2 = st.columns(2)
        with m1:
            st.metric("ANOMALIES FOUND", value=num_anomalies, delta="CRITICAL" if num_anomalies > 0 else "SECURE", delta_color="inverse")
        with m2:
            st.metric("INFERENCE LATENCY", value=latency, delta="OPTIMIZED" if raw_latency < 100 else "DEGRADED")
            
        st.divider()
        
        # Hazard Status Section (Visual Alert)
        if num_anomalies > 0:
            st.error(f"🚨 ALERT: {num_anomalies} Potential Ignition Points Detected")
            st.write("---")
            
            # Confidence Metrics of the first detection for professional detail
            conf_score = float(results[0].boxes.conf[0])
            st.write(f"Confidence Level: **{conf_score*100:.1f}%**")
            # Custom Progress Bar for Confidence
            # The color shifts to red automatically at high levels in standard Streamlit, but our CSS handles overall design.
            st.progress(conf_score) 
        else:
            st.success("🛡️ SCAN COMPLETE: No hazards detected in target region.")
    else:
        st.caption("Awaiting analysis...")
    
    st.divider()
    
    # --- GEOSPATIAL VIEW SECTION ---
    st.subheader("📍 Target Area Mapping")
    
    # We create a simulated 'Target' (e.g., Rajasthan, India) for visual impact
    # Centered near Jaipur (26.91, 75.78)
    map_data = pd.DataFrame({'lat': [26.9124], 'lon': [75.7873]})
    # Professional-looking map showing where the simulated 'satellite' is pointed
    st.map(map_data, zoom=11, size=20)
    st.caption("Coordinate System: WGS 84 | Sensor Footprint: 25km x 25km")

# --- FOOTER SECTION ---
st.markdown("---")
# A cool footer designed to look like a official system readout
st.markdown("<p style='text-align: center; opacity: 0.5; font-family: monospace;'>AEROGUARD INTELLIGENCE | ENCRYPTION: AES-256 | EDGE CORE: ENABLED | ISRO RESUME DEMO v1.5</p>", unsafe_allow_html=True)