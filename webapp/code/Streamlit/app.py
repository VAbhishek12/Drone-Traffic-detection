import streamlit as st
import os, cv2, time, base64, json, folium, requests, csv, io
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
from fpdf import FPDF
from streamlit_folium import st_folium
from PIL import Image

# --- IMPORT CUSTOM HANDLERS ---
from vlm_handler import run_vlm_ollama
from llm_handler import run_local_llm

# --- CONFIGURATION & PAGE SETUP ---
st.set_page_config(page_title="Drone Vision Analyser", layout="wide")
st.markdown("""
    <style>
    .main { background-color: #000000; color: #ffffff; }
    .stButton>button { background-color: #ff5c00; color: white; }
    </style>
    """, unsafe_allow_html=True)

OLLAMA_VLM_MODEL = "gemma3:latest" 
SAVE_DIR = "Analytics_Reports"
os.makedirs(SAVE_DIR, exist_ok=True)

# --- MODEL LOADING (CACHED) ---
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

@st.cache_resource
def load_models():
    m8 = YOLO(os.path.join(MODEL_DIR, "YOLO8.pt"))
    m11 = YOLO(os.path.join(MODEL_DIR, "YOLO11.pt"))
    m26 = YOLO(os.path.join(MODEL_DIR, "YOLO26.pt"))
    return [(m8, "YOLOv8"), (m11, "YOLOv11"), (m26, "YOLOv26")]

MODELS = load_models()

# --- SESSION STATE INITIALIZATION ---
if "all_counts" not in st.session_state:
    st.session_state.all_counts = {}
if "vlm_history" not in st.session_state:
    st.session_state.vlm_history = []
if "llm_history" not in st.session_state:
    st.session_state.llm_history = []
if "meta" not in st.session_state:
    st.session_state.meta = {}
if "snap" not in st.session_state:
    st.session_state.snap = None
if "route_coords" not in st.session_state:
    st.session_state.route_coords = []
if "processing" not in st.session_state:
    st.session_state.processing = False

# --- HELPERS ---
def get_road_route(lat1, lon1, lat2, lon2):
    try:
        url = f"http://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson"
        r = requests.get(url, timeout=5).json()
        if r['code'] == 'Ok': return [[p[1], p[0]] for p in r['routes'][0]['geometry']['coordinates']]
    except: pass
    return [[lat1, lon1], [lat2, lon2]]

def clean_text(text):
    if not text: return ""
    text = text.replace("***", "").replace("**", "").replace("*", "")
    replacements = {"\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2026": "..."}
    for k, v in replacements.items(): text = text.replace(k, v)
    return text.encode('latin-1', 'replace').decode('latin-1')

# --- UI LAYOUT ---
st.title("🛰️ Drone Video Analytic System for Indian Roads")

# Sidebar for Inputs
with st.sidebar:
    st.header("Control Panel")
    uploaded_file = st.file_uploader("Upload Drone Video", type=["mp4", "avi", "mov"])
    
    st.subheader("Coordinates")
    col1, col2 = st.columns(2)
    lat1 = col1.number_input("Start Lat", value=17.16037)
    lon1 = col2.number_input("Start Lon", value=79.30248)
    lat2 = col1.number_input("End Lat", value=17.06868)
    lon2 = col2.number_input("End Lon", value=79.80553)
    
    start_btn = st.button("🚀 Start Processing", use_container_width=True)
    stop_btn = st.button("🛑 Stop", use_container_width=True)

# Main Dashboard Area
col_vid, col_map = st.columns([2, 1])

with col_vid:
    st.subheader("Live Detection Feeds")
    v8_img = st.empty()
    v11_img = st.empty()
    v26_img = st.empty()
    status_text = st.empty()

with col_map:
    st.subheader("Route Map")
    map_placeholder = st.empty()

# Bottom Section: AI Analysis
st.divider()
col_ai1, col_ai2 = st.columns(2)

with col_ai1:
    st.subheader("Vision Language Model (VLM)")
    vlm_prompt = st.text_input("VLM Prompt", "Describe the traffic and surroundings.")
    if st.button("Query VLM"):
        if st.session_state.snap is not None:
            with st.spinner("Thinking..."):
                res = run_vlm_ollama(st.session_state.snap, vlm_prompt, OLLAMA_VLM_MODEL)
                st.session_state.vlm_history.append({"prompt": vlm_prompt, "response": res})
                st.write(res)
        else:
            st.warning("No frame captured yet.")

with col_ai2:
    st.subheader("Large Language Model (LLM)")
    llm_prompt = st.text_input("LLM Prompt", "Summarize this video.")
    if st.button("Ask LLM"):
        with st.spinner("Generating report..."):
            res = run_local_llm(llm_prompt, st.session_state.all_counts, "", st.session_state.meta)
            st.session_state.llm_history.append({"prompt": llm_prompt, "response": res})
            st.write(res)

# Display Histories
with st.expander("View AI Conversation History"):
    st.write("**VLM History**", st.session_state.vlm_history)
    st.write("**LLM History**", st.session_state.llm_history)

# Reports Section
st.divider()
c1, c2, c3 = st.columns(3)
if c1.button("📄 Generate PDF"):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, clean_text("Drone Video Analytics Report"), ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, clean_text(f"File: {st.session_state.meta.get('File', 'N/A')}"), ln=True)
    pdf.cell(0, 8, clean_text(f"Route: {st.session_state.meta.get('Start', '-')}  ->  {st.session_state.meta.get('End', '-')}"), ln=True)
    pdf.ln(4)

    for model_name, detections in st.session_state.all_counts.items():
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, clean_text(model_name), ln=True)
        pdf.set_font("Helvetica", "", 10)
        if detections:
            for obj, cnt in detections.items():
                pdf.cell(0, 6, clean_text(f"  {obj}: {cnt}"), ln=True)
        else:
            pdf.cell(0, 6, clean_text("  No detections recorded."), ln=True)
        pdf.ln(2)

    if st.session_state.vlm_history:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, clean_text("VLM Observations"), ln=True)
        pdf.set_font("Helvetica", "", 10)
        for entry in st.session_state.vlm_history[-5:]:
            pdf.multi_cell(0, 6, clean_text(f"Q: {entry['prompt']}\nA: {entry['response']}"))
            pdf.ln(1)

    pdf_path = os.path.join(SAVE_DIR, f"Analytics_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")
    pdf.output(pdf_path)
    st.success(f"PDF generated: {pdf_path}")

if c2.button("📊 Generate CSV"):
    path = os.path.join(SAVE_DIR, "Detections.csv")
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f); writer.writerow(["Model", "Class", "Count"])
        for m, det in st.session_state.all_counts.items():
            for c, cnt in det.items(): writer.writerow([m, c, cnt])
    st.success(f"CSV saved to {path}")

# --- PROCESSING LOGIC ---
if start_btn and uploaded_file:
    st.session_state.processing = True
    st.session_state.all_counts = {n: defaultdict(int) for _, n in MODELS}
    st.session_state.route_coords = get_road_route(lat1, lon1, lat2, lon2)
    st.session_state.meta = {"File": uploaded_file.name, "Start": f"{lat1},{lon1}", "End": f"{lat2},{lon2}"}
    
    # Save uploaded file temporarily
    tfile = io.BytesIO(uploaded_file.read())
    temp_path = "temp_video.mp4"
    with open(temp_path, "wb") as f:
        f.write(tfile.getbuffer())

    cap = cv2.VideoCapture(temp_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fid = 0

    while cap.isOpened() and st.session_state.processing:
        ret, frame = cap.read()
        if not ret: break
        
        fid += 1
        frame_disp = cv2.resize(frame, (640, 480))
        
        # Capture snapshot for VLM every 20 frames
        if fid % 20 == 0:
            st.session_state.snap = cv2.cvtColor(frame_disp.copy(), cv2.COLOR_BGR2RGB)
            
        # Detections
        outs = []
        for model, name in MODELS:
            res = model(frame_disp, conf=0.25, verbose=False)[0]
            img = res.plot()
            for cls in res.boxes.cls: 
                st.session_state.all_counts[name][model.names[int(cls)]] += 1
            outs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        # Update UI
        v8_img.image(outs[0], channels="RGB")
        v11_img.image(outs[1], channels="RGB")
        v26_img.image(outs[2], channels="RGB")
        status_text.text(f"Processing Frame {fid}/{total_frames}")

        # Update Map every 30 frames
        if fid % 30 == 0:
            m = folium.Map(location=st.session_state.route_coords[min(fid//30, len(st.session_state.route_coords)-1)], zoom_start=14)
            folium.PolyLine(st.session_state.route_coords, color="#ff5c00", weight=5).add_to(m)
            map_placeholder.html(m._repr_html_())

    cap.release()
    st.session_state.processing = False
    st.success("Processing Complete!")

if stop_btn:
    st.session_state.processing = False
    st.warning("Stopping...")