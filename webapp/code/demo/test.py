import cv2
import time
import gradio as gr
import pandas as pd
from ultralytics import YOLO
from collections import defaultdict
import os
import shutil
from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet


stop_flag = False
os.makedirs("outputs", exist_ok=True)

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

model_v8 = YOLO(os.path.join(MODEL_DIR, "YOLO8.pt"))
model_v11 = YOLO(os.path.join(MODEL_DIR, "YOLO11.pt"))
model_v26 = YOLO(os.path.join(MODEL_DIR, "YOLO26.pt"))

models = [
    (model_v8, "YOLOv8"),
    (model_v11, "YOLOv11"),
    (model_v26, "YOLOv26")
]

def safe_copy(src, dst):
    for _ in range(10):
        try:
            shutil.copy(src, dst)
            return True
        except:
            time.sleep(0.5)
    return False


def save_csv(counts):
    rows = []
    all_objs = set()

    for m in counts.values():
        all_objs.update(m.keys())

    for model, objs in counts.items():
        row = {"Model": model}
        for obj in all_objs:
            row[obj] = objs.get(obj, 0)
        rows.append(row)

    path = os.path.join("outputs", "data.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def save_pdf(counts, llm_text, vlm_text):
    path = "outputs/report.pdf"
    doc = SimpleDocTemplate(path)
    styles = getSampleStyleSheet()

    content = [Paragraph("Drone Analysis Report", styles["Title"])]

    for model, objs in counts.items():
        content.append(Paragraph(f"<b>{model}</b>", styles["Heading2"]))
        for obj, val in objs.items():
            content.append(Paragraph(f"{obj}: {val}", styles["Normal"]))

    content.append(Paragraph("<b>VLM Output:</b>", styles["Heading2"]))
    content.append(Paragraph(vlm_text, styles["Normal"]))

    content.append(Paragraph("<b>LLM Output:</b>", styles["Heading2"]))
    content.append(Paragraph(llm_text, styles["Normal"]))

    doc.build(content)
    return path


def show_map(slat, slon, elat, elon):
    return f"""
    <iframe width="100%" height="400"
    src="https://www.google.com/maps?q={slat},{slon}&output=embed">
    </iframe>
    """

# LLM + VLM (placeholder)

def run_ai():
    return (
        "VLM: Vehicles detected in moderate traffic.",
        "LLM: Traffic is flowing smoothly with occasional congestion."
    )


def process_video(file):

    global stop_flag
    stop_flag = False

    video_path = file.name
    safe_path = "outputs/input.mp4"

    if not safe_copy(video_path, safe_path):
        return None, None, None, None, None, "❌ File error"

    cap = cv2.VideoCapture(safe_path)

    counts = {
        "YOLOv8": defaultdict(int),
        "YOLOv11": defaultdict(int),
        "YOLOv26": defaultdict(int)
    }

    while True:

        if stop_flag:
            break

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (640, 480))
        outputs = []

        for model, name in models:
            start = time.time()

            results = model(frame)[0]
            img = results.plot()

            end = time.time()
            fps = int(1/(end-start))
            latency = int((end-start)*1000)

            # count
            if results.boxes is not None:
                for cls in results.boxes.cls:
                    counts[name][model.names[int(cls)]] += 1

            # HUD
            cv2.putText(img, f"{name}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,0,255),2)
            cv2.putText(img, f"FPS:{fps}", (10,60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,255),2)
            cv2.putText(img, f"Latency:{latency}ms", (10,90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,0,0),2)

            # BLACK TEXT FIX
            y=120
            for obj,cnt in list(counts[name].items())[:5]:
                cv2.rectangle(img,(10,y-15),(220,y+5),(255,255,255),-1)
                cv2.putText(img,f"{obj}:{cnt}",(12,y),
                            cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,0),1)
                y+=20

            outputs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        yield outputs[0], outputs[1], outputs[2], None, None, "Processing..."

    cap.release()

    csv_path = save_csv(counts)
    vlm_text, llm_text = run_ai()
    pdf_path = save_pdf(counts, llm_text, vlm_text)

    return None, None, None, csv_path, pdf_path, "✅ Done"


def stop():
    global stop_flag
    stop_flag = True
    return "Stopped"


# UI

with gr.Blocks() as demo:

    gr.Markdown("<center><h1>Drone Video Analysis with YOLO Models</h1></center>")

    video = gr.File(label="Upload Video")

    run = gr.Button("Start")
    stop_btn = gr.Button("Stop")

    with gr.Row():
        o1 = gr.Image(label="YOLOv8")
        o2 = gr.Image(label="YOLOv11")
        o3 = gr.Image(label="YOLOv26")

    csv_out = gr.File(label="CSV Output")
    pdf_out = gr.File(label="PDF Report")

    status = gr.Textbox()

    # Map
    gr.Markdown("## Map")
    slat = gr.Textbox(label="Start Lat")
    slon = gr.Textbox(label="Start Lon")
    elat = gr.Textbox(label="End Lat")
    elon = gr.Textbox(label="End Lon")

    map_btn = gr.Button("Show Map")
    map_view = gr.HTML()


    gr.Markdown("## AI Outputs")
    vlm = gr.Textbox(label="VLM")
    llm = gr.Textbox(label="LLM")

    run.click(process_video,
              inputs=video,
              outputs=[o1,o2,o3,csv_out,pdf_out,status])

    stop_btn.click(stop, outputs=status)

    map_btn.click(show_map,
                  inputs=[slat,slon,elat,elon],
                  outputs=map_view)

demo.launch()