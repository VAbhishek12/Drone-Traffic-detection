import os, sys, cv2, time, base64, json
from collections import defaultdict, Counter
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
import gradio as gr

# --- VLM CONFIGURATION ---
# Reads the API key from an environment variable instead of hardcoding it.
# Set GEMINI_API_KEY before running (or switch backend to 'clip' to run fully offline).
VLM_CONFIG = {
    "backend": "google", # Options: 'google', 'openai', 'clip'
    "api_key": os.environ.get("GEMINI_API_KEY", "")
}

# ==============================================================================
# Local cache redirect (optional — set MODEL_CACHE_DIR to point HF/torch caches
# somewhere other than the default user cache directory)

BASE_CACHE_DIR = os.environ.get("MODEL_CACHE_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".cache"))
os.makedirs(BASE_CACHE_DIR, exist_ok=True)
os.environ['HF_HOME'] = os.path.join(BASE_CACHE_DIR, "hf_cache")
os.environ['TORCH_HOME'] = os.path.join(BASE_CACHE_DIR, "torch_cache")
os.environ['TEMP'] = os.path.join(BASE_CACHE_DIR, "temp")
os.environ['TMP'] = os.path.join(BASE_CACHE_DIR, "temp")
for folder in ["hf_cache", "torch_cache", "temp"]:
    os.makedirs(os.path.join(BASE_CACHE_DIR, folder), exist_ok=True)

# Import custom VLM handler
from vlm_handler import run_vlm, _clip as clip_logic, load_clip

try: 
    from fpdf import FPDF
    HAS_PDF = True
except: HAS_PDF = False
try: 
    import pandas as pd
    HAS_PD = True
except: HAS_PD = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(SAVE_DIR, exist_ok=True)

# Models
model_v8  = YOLO(os.path.join(BASE_DIR, "YOLO8.pt"))
model_v11 = YOLO(os.path.join(BASE_DIR, "YOLO11.pt"))
model_v26 = YOLO(os.path.join(BASE_DIR, "YOLO26.pt"))
MODELS = [(model_v8, "YOLOv8"), (model_v11, "YOLOv11"), (model_v26, "YOLOv26")]

stop_flag = pause_flag = False
all_counts = {}
session = {"snap": None, "vlm_log": [], "meta": {}, "clip_counts": Counter()}

# Logos (optional — add your own logo files under BASE_DIR/logos/ to enable)
def b64img(p, h=52):
    try:
        d = open(p, "rb").read()
        ext = Path(p).suffix.lstrip(".").replace("jpg", "jpeg")
        return f"<img src='data:image/{ext};base64,{base64.b64encode(d).decode()}' style='height:{h}px;object-fit:contain'/>"
    except: return ""

LH = ""
RH = ""

# UI Helpers
def draw_hud(img, name, fps, lat, counts):
    H, W = img.shape[:2]
    cv2.putText(img, name, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(img, f"FPS:{fps} Lat:{lat:.0f}ms", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    y = H - 10 - min(len(counts), 5) * 20
    for obj, cnt in list(counts.items())[:5]:
        cv2.rectangle(img, (5, y - 14), (200, y + 4), (255, 255, 255), -1)
        cv2.putText(img, f"{obj}:{cnt}", (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        y += 20

def build_map(lat1, lon1, lat2, lon2, prog):
    clat = round(lat1 + (lat2 - lat1) * prog, 5)
    clon = round(lon1 + (lon2 - lon1) * prog, 5)
    gmap = f"https://maps.google.com/maps?q={clat},{clon}&z=17&output=embed&t=k"
    return (f"<iframe width='100%' height='320' frameborder='0' src='{gmap}' style='border-radius:8px;border:1px solid #333'></iframe>"
            f"<div style='color:#888;font-size:0.72rem;margin-top:4px'>▶ {lat1},{lon1} &nbsp;→&nbsp; ★ {clat},{clon} &nbsp;→&nbsp; ■ {lat2},{lon2} &nbsp;|&nbsp; {prog*100:.1f}%</div>")

def save_csv(counts):
    if not HAS_PD: return None
    objs = sorted({o for m in counts.values() for o in m})
    rows = [{"Model": mn, **{o: counts[mn].get(o, 0) for o in objs}} for mn in counts]
    p = f"{SAVE_DIR}/counts_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    pd.DataFrame(rows).to_csv(p, index=False); return p

def save_pdf(counts, vlm_log, meta):
    if not HAS_PDF: return None
    try:
        pdf = FPDF(); pdf.add_page()
        pdf.set_fill_color(255, 92, 0); pdf.rect(0, 0, 210, 30, 'F')
        pdf.set_font("Helvetica", "B", 20); pdf.set_text_color(255, 255, 255)
        pdf.cell(0, 20, "Drone Vision Analysis Report", ln=True, align="C")
        pdf.ln(15); pdf.set_text_color(0, 0, 0); pdf.set_font("Helvetica", "I", 10)
        pdf.cell(0, 10, f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=True, align="R")
        pdf.ln(5)
        pdf.set_font("Helvetica", "B", 14); pdf.set_fill_color(230, 230, 230)
        pdf.cell(0, 10, " 1. Video & Location Metadata", ln=True, fill=True)
        pdf.ln(3); pdf.set_font("Helvetica", "", 11)
        for k, v in meta.items():
            pdf.set_font("Helvetica", "B", 11); pdf.write(7, f"{k}: "); pdf.set_font("Helvetica", "", 11); pdf.write(7, f"{v}\n")
        pdf.ln(10)
        pdf.set_font("Helvetica", "B", 14); pdf.cell(0, 10, " 2. Detection Results (YOLO)", ln=True, fill=True)
        pdf.ln(5); pdf.set_font("Helvetica", "B", 10); pdf.set_fill_color(200, 200, 200)
        objs = sorted({o for m in counts.values() for o in m}); mnames = list(counts.keys())
        cw = 180 / (len(mnames) + 1)
        pdf.cell(cw, 8, "Object", border=1, fill=True)
        for mn in mnames: pdf.cell(cw, 8, mn, border=1, fill=True)
        pdf.ln(); pdf.set_font("Helvetica", "", 10)
        for o in objs:
            pdf.cell(cw, 7, o, border=1)
            for mn in mnames: pdf.cell(cw, 7, str(counts[mn].get(o, 0)), border=1)
            pdf.ln()
        pdf.set_font("Helvetica", "B", 10); pdf.cell(cw, 8, "TOTAL", border=1)
        for mn in mnames: pdf.cell(cw, 8, str(sum(counts[mn].values())), border=1)
        pdf.ln(15)
        if vlm_log:
            pdf.set_font("Helvetica", "B", 14); pdf.cell(0, 10, " 3. VLM Analysis Log", ln=True, fill=True)
            pdf.ln(5)
            for i, entry in enumerate(vlm_log, 1):
                pdf.set_font("Helvetica", "B", 10); pdf.set_text_color(100, 100, 100)
                pdf.multi_cell(0, 7, f"Q{i}: {entry['prompt']}")
                pdf.set_font("Helvetica", "", 10); pdf.set_text_color(0, 0, 0)
                pdf.multi_cell(0, 7, f"A: {entry['answer']}"); pdf.ln(4)
                pdf.cell(0, 0, "", border='T', ln=True); pdf.ln(4)
        p = f"{SAVE_DIR}/report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        pdf.output(p); return p
    except Exception as e:
        print(f"PDF Error: {e}"); return None

# Control Logic
def stop_fn():
    global stop_flag, all_counts; stop_flag = True
    if all_counts: save_csv(all_counts)
    return "Stopped."
def pause_fn(): global pause_flag; pause_flag = True; return "Paused."
def resume_fn(): global pause_flag; pause_flag = False; return "Resumed."

# Video Processing
def process_video(file, lat1, lon1, lat2, lon2, clip_labels):
    global stop_flag, pause_flag, all_counts, session
    stop_flag = pause_flag = False
    session["clip_counts"] = Counter(); session["vlm_log"] = []
    path = file.name if hasattr(file, "name") else str(file)
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        yield None, None, None, build_map(lat1, lon1, lat2, lon2, 0), "Cannot open video", None; return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps_v = cap.get(cv2.CAP_PROP_FPS) or 30
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = round(total_frames / fps_v, 2)
    try: sz = round(os.path.getsize(path) / (1024*1024), 2)
    except: sz = "Unknown"

    session["meta"] = {
        "File": os.path.basename(path), "Res": f"{W0}x{H0}", "Frames": total_frames,
        "FPS": f"{fps_v:.2f}", "Duration": f"{duration}s", "Size": f"{sz}MB",
        "Start GPS": f"{lat1},{lon1}", "End GPS": f"{lat2},{lon2}", "Date": datetime.now().strftime('%Y-%m-%d')
    }

    counts = {n: defaultdict(int) for _, n in MODELS}
    fbufs = [[] for _ in MODELS]
    fid, snap = 0, None

    while True:
        if stop_flag: break
        while pause_flag:
            time.sleep(0.05)
            if stop_flag: break
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.resize(frame, (640, 480)); fid += 1; prog = fid / total_frames
        if fid % 10 == 0:
            snap = cv2.cvtColor(frame.copy(), cv2.COLOR_BGR2RGB)
            session["snap"] = snap
        clip_status = ""
        if fid % 30 == 0 and snap is not None:
            res = clip_logic(snap, clip_labels)
            if isinstance(res, (tuple, list)) and len(res) == 2:
                label, score = res
                if score > 0:
                    session["clip_counts"][label] += 1
                    top = session["clip_counts"].most_common(1)[0][0]
                    clip_status = f" | Top CLIP: {top}"
        outs = []
        for i, (model, name) in enumerate(MODELS):
            t0 = time.time()
            res = model(frame, conf=0.25, verbose=False)[0]
            lat = (time.time()-t0)*1000; fbufs[i].append(lat); fbufs[i]=fbufs[i][-8:]
            fps = int(1000/(sum(fbufs[i])/len(fbufs[i])))
            img = res.plot()
            if res.boxes:
                for cls in res.boxes.cls: counts[name][model.names[int(cls)]] += 1
            draw_hud(img, name, fps, lat, counts[name])
            outs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        map_update = build_map(lat1, lon1, lat2, lon2, prog) if fid % 15 == 0 or fid == 1 else gr.update()
        yield outs[0], outs[1], outs[2], map_update, f"Frame {fid}/{total_frames} ({prog*100:.1f}%){clip_status}", snap

    cap.release()
    all_counts = {n: dict(counts[n]) for _, n in MODELS}
    save_csv(all_counts)
    yield None, None, None, build_map(lat1, lon1, lat2, lon2, 1.0), "Done. CSV saved.", snap

def vlm_fn(prompt, snap):
    ans = run_vlm(snap, prompt, VLM_CONFIG)
    session["vlm_log"].append({"prompt": prompt, "answer": ans})
    return ans

def report_fn():
    if not all_counts: return "Run video first."
    save_csv(all_counts)
    p = save_pdf(all_counts, session["vlm_log"], session["meta"])
    return f"Saved to {p}" if p else "PDF Generation Failed."

# UI
CSS = """
*{font-family:Arial,sans-serif!important}
body,.gradio-container{background:#000!important;color:#fff!important}
.gr-box,.gr-panel{background:#111!important;border:1px solid #2a2a2a!important;border-radius:8px!important}
input,textarea,select{background:#111!important;color:#fff!important;border:1px solid #444!important}
label{color:#bbb!important;text-transform:none!important;letter-spacing:0!important;font-size:0.8rem!important}
.gr-button-primary{background:#ff5c00!important;color:#fff!important;border:none!important;font-weight:bold!important}
.gr-button{background:#1c1c1c!important;color:#fff!important;border:1px solid #444!important}
footer{display:none!important}
"""

with gr.Blocks(css=CSS, title="Drone Vision Analyser") as demo:
    gr.HTML(f"""<div style='display:flex;justify-content:space-between;align-items:center;padding:12px 28px;border-bottom:1px solid #1e1e1e;background:#000'>
      <div style='display:flex;gap:18px;align-items:center'>{LH}</div>
      <div style='text-align:center'>
        <div style='font-size:1.25rem;font-weight:bold;color:#fff'>Drone Video Analysis with YOLO & CLIP</div>
        <div style='font-size:0.7rem;color:#555;margin-top:2px'>Full Video CLIP Analysis · YOLOv8/11/26 · Map · VLM · Reports</div>
      </div>
      <div style='display:flex;gap:18px;align-items:center'>{RH}</div>
    </div>""")

    gr.HTML("<p style='color:#666;font-size:0.75rem;margin:10px 4px 4px'>INPUT</p>")
    with gr.Row():
        video = gr.File(label="Upload Video (MP4)")
        with gr.Column():
            with gr.Row():
                lat1=gr.Number(value=17.38,label="Start Lat",precision=5)
                lon1=gr.Number(value=78.48,label="Start Lon",precision=5)
            with gr.Row():
                lat2=gr.Number(value=17.40,label="End Lat",precision=5)
                lon2=gr.Number(value=78.51,label="End Lon",precision=5)
            clip_labels_input = gr.Textbox(label="CLIP Video Labels", value="car, bus, truck, motorcycle, person, trees, building")
    
    start_btn = gr.Button("Start Processing", variant="primary", size="lg")

    gr.HTML("<p style='color:#666;font-size:0.75rem;margin:10px 4px 4px'>DETECTION OUTPUT</p>")
    with gr.Row():
        out1=gr.Image(label="YOLOv8"); out2=gr.Image(label="YOLOv11"); out3=gr.Image(label="YOLOv26")
    with gr.Row():
        stop_btn=gr.Button("Stop"); pause_btn=gr.Button("Pause"); resume_btn=gr.Button("Resume", variant="primary")
    status=gr.Textbox(label="Status", interactive=False)

    gr.HTML("<p style='color:#666;font-size:0.75rem;margin:10px 4px 4px'>LIVE ROUTE MAP</p>")
    map_out = gr.HTML(build_map(17.38,78.48,17.40,78.51,0))

    gr.HTML("<hr style='border-color:#1e1e1e;margin:12px 0'><p style='color:#666;font-size:0.75rem;margin:4px 0 8px'>VLM INTERACTION</p>")
    with gr.Row():
        with gr.Column():
            vlm_prompt = gr.Textbox(label="Prompt", placeholder="Ask about the scene...", lines=2)
            vlm_btn = gr.Button("Ask VLM", variant="primary")
        with gr.Column():
            vlm_out = gr.Textbox(label="Response", lines=4, interactive=False)

    report_btn = gr.Button("Generate Full Report (PDF + CSV)", variant="primary")
    report_status = gr.Textbox(label="Report Status", interactive=False)

    _snap = gr.State(None)

    start_btn.click(process_video, inputs=[video,lat1,lon1,lat2,lon2, clip_labels_input], outputs=[out1,out2,out3,map_out,status,_snap])
    stop_btn.click(stop_fn, outputs=status)
    pause_btn.click(pause_fn, outputs=status)
    resume_btn.click(resume_fn, outputs=status)
    vlm_btn.click(vlm_fn, inputs=[vlm_prompt, _snap], outputs=vlm_out)
    report_btn.click(report_fn, outputs=report_status)

if __name__ == "__main__":
    print("🚀 Initializing CLIP model on Disk E...")
    try: load_clip(); print("CLIP Model ready!")
    except Exception as e: print(f"CLIP Pre-load failed: {e}")
    demo.launch()