import os, cv2, time, base64, json, folium, requests, csv
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
import gradio as gr
from fpdf import FPDF

# --- IMPORT CUSTOM HANDLERS ---
from vlm_handler import run_vlm_ollama
from llm_handler import run_local_llm

# --- CONFIGURATION ---
OLLAMA_VLM_MODEL = "gemma3:latest"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(SAVE_DIR, exist_ok=True)

# --- MODELS ---
model_v8  = YOLO(os.path.join(BASE_DIR, "YOLO8.pt"))
model_v11 = YOLO(os.path.join(BASE_DIR, "YOLO11.pt"))
model_v26 = YOLO(os.path.join(BASE_DIR, "YOLO26.pt"))
MODELS = [(model_v8, "YOLOv8"), (model_v11, "YOLOv11"), (model_v26, "YOLOv26")]

# --- GLOBAL STATE ---
stop_flag = False
pause_flag = False
all_counts = {}
session = {
    "snap": None, 
    "meta": {}, 
    "route_coords": [], 
    "vlm_history": [], 
    "llm_history": []
}

# --- UI HELPERS: LOGOS (optional, add your own logo files under BASE_DIR to enable) ---
def b64img(p, h=52):
    try:
        d = open(p, "rb").read()
        ext = Path(p).suffix.lstrip(".").replace("jpg", "jpeg")
        return f"<img src='data:image/{ext};base64,{base64.b64encode(d).decode()}' style='height:{h}px;object-fit:contain'/>"
    except: return ""

LH = ""
RH = ""

# --- MAP LOGIC (GOOGLE MAPS HYBRID WITH NAMES) ---
def build_map(route_coords, progress):
    if not route_coords: return "<div>Map Loading...</div>"
    idx = int(progress * (len(route_coords) - 1))
    clat, clon = route_coords[idx]
    
    m = folium.Map(location=route_coords[len(route_coords)//2], zoom_start=14, tiles=None)
    
    # 1. Google Roadmap
    folium.TileLayer(
        tiles='https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}',
        attr='Google', name='Google Street View', overlay=False, control=True
    ).add_to(m)
    
    # 2. Google Satellite Hybrid (Includes Area Names/Labels)
    folium.TileLayer(
        tiles='https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}',
        attr='Google', name='Google Satellite (with Names)', overlay=False, control=True
    ).add_to(m)

    folium.PolyLine(route_coords, color="#ff5c00", weight=5, opacity=0.8).add_to(m)
    folium.Marker([clat, clon], icon=folium.Icon(color='blue', icon='plane', prefix='fa'), tooltip="Drone").add_to(m)
    folium.LayerControl(position='topright', collapsed=False).add_to(m)
    
    return f"<div style='border:1px solid #333; border-radius:8px; overflow:hidden;'>{m._repr_html_()}</div>"

def get_road_route(lat1, lon1, lat2, lon2):
    try:
        url = f"http://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson"
        r = requests.get(url, timeout=5).json()
        if r['code'] == 'Ok': return [[p[1], p[0]] for p in r['routes'][0]['geometry']['coordinates']]
    except: pass
    return [[lat1, lon1], [lat2, lon2]]

# --- CONTROL FUNCTIONS ---
def stop_fn(): 
    global stop_flag; stop_flag = True
    return "Status: Execution Stopped."

def pause_fn(): 
    global pause_flag; pause_flag = True
    return "Status: Paused."

def resume_fn(): 
    global pause_flag; pause_flag = False
    return "Status: Resumed/Processing..."

# --- AI WRAPPERS ---
def handle_vlm_query(prompt, snap):
    if snap is None: return "Please capture a frame first."
    response = run_vlm_ollama(snap, prompt, OLLAMA_VLM_MODEL)
    session["vlm_history"].append({"prompt": prompt, "response": response})
    return response

def handle_llm_query(prompt):
    response = run_local_llm(prompt, all_counts, "", session["meta"])
    session["llm_history"].append({"prompt": prompt, "response": response})
    return response

# --- REPORT GENERATION (FIXED FOR UNICODE AND HISTORY) ---
def clean_text(text):
    """Removes markdown symbols and fixes Latin-1 encoding for PDF safety"""
    if not text: return ""
    text = text.replace("***", "").replace("**", "").replace("*", "")
    # Fix common Unicode characters that crash FPDF
    replacements = {
        "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2026": "..."
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode('latin-1', 'replace').decode('latin-1')

def trigger_pdf():
    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, "Drone Analysis Report for Indian Roads ", ln=True, align='C')
        
        # 1. Metadata
        pdf.set_font("Arial", "B", 12); pdf.ln(5); pdf.cell(0, 10, "1. METADATA", ln=True)
        pdf.set_font("Arial", "", 10)
        for k, v in session["meta"].items():
            pdf.cell(0, 7, clean_text(f"{k}: {v}"), ln=True)
        
        # 2. Detections
        pdf.ln(5); pdf.set_font("Arial", "B", 12); pdf.cell(0, 10, "2. DETECTIONS", ln=True)
        pdf.set_font("Arial", "", 10)
        pdf.multi_cell(0, 7, clean_text(json.dumps(all_counts, indent=2)))
        
        # 3. VLM History
        if session["vlm_history"]:
            pdf.ln(5); pdf.set_font("Arial", "B", 12); pdf.cell(0, 10, "3. VLM ANALYSIS LOG", ln=True)
            for idx, item in enumerate(session["vlm_history"]):
                pdf.set_font("Arial", "B", 10); pdf.cell(0, 7, f"Query {idx+1}: {clean_text(item['prompt'])}", ln=True)
                pdf.set_font("Arial", "", 10); pdf.multi_cell(0, 7, clean_text(item['response']))
                pdf.ln(2)
        
        # 4. LLM History
        if session["llm_history"]:
            pdf.ln(5); pdf.set_font("Arial", "B", 12); pdf.cell(0, 10, "4. LLM ANALYSIS LOG", ln=True)
            for idx, item in enumerate(session["llm_history"]):
                pdf.set_font("Arial", "B", 10); pdf.cell(0, 7, f"Query {idx+1}: {clean_text(item['prompt'])}", ln=True)
                pdf.set_font("Arial", "", 10); pdf.multi_cell(0, 7, clean_text(item['response']))
                pdf.ln(2)
        
        report_path = os.path.join(SAVE_DIR, f"Analytics_Report_{datetime.now().strftime('%H%M%S')}.pdf")
        pdf.output(report_path)
        return report_path
    except: return None

def trigger_csv():
    path = os.path.join(SAVE_DIR, "Detections.csv")
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f); writer.writerow(["Model", "Class", "Count"])
        for m, det in all_counts.items():
            for c, cnt in det.items(): writer.writerow([m, c, cnt])
    return path

# --- VIDEO PROCESSING LOOP ---
def process_video(file, lat1, lon1, lat2, lon2):
    global stop_flag, pause_flag, all_counts, session
    stop_flag = pause_flag = False
    session["vlm_history"] = []
    session["llm_history"] = []
    session["route_coords"] = get_road_route(lat1, lon1, lat2, lon2)
    
    cap = cv2.VideoCapture(file.name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    session["meta"] = {"File": os.path.basename(file.name), "Start": f"{lat1},{lon1}", "End": f"{lat2},{lon2}"}
    
    counts = {n: defaultdict(int) for _, n in MODELS}
    fid = 0
    while True:
        if stop_flag: break
        if pause_flag:
            time.sleep(0.5)
            yield gr.update(), gr.update(), gr.update(), gr.update(), "Status: Paused", gr.update()
            continue

        ret, frame = cap.read()
        if not ret: break
        fid += 1; prog = fid / total_frames
        frame_disp = cv2.resize(frame, (640, 480))
        if fid % 20 == 0: session["snap"] = cv2.cvtColor(frame_disp.copy(), cv2.COLOR_BGR2RGB)
            
        outs = []
        for model, name in MODELS:
            res = model(frame_disp, conf=0.25, verbose=False)[0]
            img = res.plot()
            for cls in res.boxes.cls: counts[name][model.names[int(cls)]] += 1
            outs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            
        map_update = build_map(session["route_coords"], prog) if fid % 30 == 0 or fid == 1 else gr.update()
        yield outs[0], outs[1], outs[2], map_update, f"Processing Frame {fid}/{total_frames}", session["snap"]

    all_counts = {n: dict(counts[n]) for _, n in MODELS}    
    cap.release()

# --- UI CODE ---
CSS = "* {font-family:Arial,sans-serif!important} body,.gradio-container{background:#fff!important;color:#fff!important} .gr-button-primary{background:#ff5c00!important} footer{display:none!important}"

with gr.Blocks(css=CSS, title="Drone Vision Analyser") as demo:
    gr.HTML(f"<div style='display:flex;justify-content:space-between;align-items:center;padding:12px 28px;background:#fff;border-bottom:1px solid #1e1e1e'><div style='display:flex;gap:18px'>{LH}</div><div style='text-align:center'><div style='font-size:1.2rem;font-weight:bold'>Drone Video Analytic System for Indian Roads</div></div><div style='display:flex;gap:18px'>{RH}</div></div>")

    with gr.Row():
        video = gr.File(label="Upload Video")
        with gr.Column():
            with gr.Row():
                lat1=gr.Number(value=17.16037, label="Start Lat")
                lon1=gr.Number(value=79.30248, label="Start Lon")
            with gr.Row():
                lat2=gr.Number(value=17.06868, label="End Lat")
                lon2=gr.Number(value=79.80553, label="End Lon")
    
    start_btn = gr.Button("Start Processing", variant="primary")
    with gr.Row():
        out1=gr.Image(label="YOLOv8"); out2=gr.Image(label="YOLOv11"); out3=gr.Image(label="YOLOv26")
    
    with gr.Row():
        stop_btn=gr.Button("Stop"); pause_btn=gr.Button("Pause"); resume_btn=gr.Button("Resume", variant="primary")
    status=gr.Textbox(label="Status", value="Ready")

    gr.HTML("<p style='color:#bbb;font-size:0.8rem;font-weight:bold'>GOOGLE MAP INTERFACE</p>")
    map_out = gr.HTML("Map loading...")

    with gr.Row():
        with gr.Column():
            vlm_p = gr.Textbox(label="VLM Prompt", value="Describe the traffic and surroundings.")
            vlm_btn = gr.Button("Query VLM", variant="primary")
            vlm_r = gr.Textbox(label="VLM Response", lines=4)
        with gr.Column():
            llm_p = gr.Textbox(label="LLM Prompt", value="Summarize this video.")
            llm_btn = gr.Button("Ask LLM", variant="primary")
            llm_r = gr.Textbox(label="LLM Report", lines=4)

    with gr.Row():
        pdf_btn = gr.Button("Generate PDF Report", variant="primary")
        csv_btn = gr.Button("Generate CSV Data")
    with gr.Row():
        pdf_file = gr.File(label="Download PDF")
        csv_file = gr.File(label="Download CSV")

    _snap = gr.State(None)
    start_btn.click(process_video, [video,lat1,lon1,lat2,lon2], [out1,out2,out3,map_out,status,_snap])
    stop_btn.click(stop_fn, outputs=status)
    pause_btn.click(pause_fn, outputs=status)
    resume_btn.click(resume_fn, outputs=status)
    vlm_btn.click(handle_vlm_query, [vlm_p, _snap], vlm_r)
    llm_btn.click(handle_llm_query, [llm_p], llm_r)
    pdf_btn.click(trigger_pdf, None, pdf_file)
    csv_btn.click(trigger_csv, None, csv_file)

if __name__ == "__main__":
    demo.launch()