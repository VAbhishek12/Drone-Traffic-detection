import cv2
import time
import gradio as gr
import pandas as pd
from ultralytics import YOLO
from collections import defaultdict
import os
import shutil


stop_flag = False

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

model_v8 = YOLO(os.path.join(MODEL_DIR, "YOLO8.pt"))
model_v11 = YOLO(os.path.join(MODEL_DIR, "YOLO11.pt"))
model_v26 = YOLO(os.path.join(MODEL_DIR, "YOLO26.pt"))

models = [
    (model_v8, "YOLOv8"),
    (model_v11, "YOLOv11"),
    (model_v26, "YOLOv26")
]

os.makedirs("outputs", exist_ok=True)


def safe_copy(src, dst):
    for i in range(10):
        try:
            shutil.copy(src, dst)
            return True
        except PermissionError:
            time.sleep(0.5)
    return False


def save_csv(counts):
    all_objects = set()
    for m in counts.values():
        all_objects.update(m.keys())

    rows = []
    for model_name, obj_dict in counts.items():
        row = {"Model": model_name}
        for obj in all_objects:
            row[obj] = obj_dict.get(obj, 0)
        rows.append(row)

    df = pd.DataFrame(rows)
    path = os.path.join("outputs", "object_counts.csv")
    df.to_csv(path, index=False)
    print("CSV saved")
    return path


def process_video(video_path):

    global stop_flag
    stop_flag = False

    # Handle Gradio input
    if isinstance(video_path, dict):
        video_path = video_path["name"]

    # 🔥 Copy to YOUR folder (NOT temp)
    safe_path = "outputs/input_video.mp4"

    if not safe_copy(video_path, safe_path):
        return None, None, None, "File access error"

    time.sleep(1)

    cap = cv2.VideoCapture(safe_path)

    if not cap.isOpened():
        return None, None, None, "Failed to open video"

    width, height = 640, 480

    output_video_path = "outputs/output.mp4"
    out_writer = cv2.VideoWriter(
        output_video_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        20,
        (width, height)
    )

    counts = {
        "YOLOv8": defaultdict(int),
        "YOLOv11": defaultdict(int),
        "YOLOv26": defaultdict(int)
    }

    while True:

        # STOP BUTTON
        if stop_flag:
            break

        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(frame, (width, height))

        outputs = []

        for model, name in models:

            start = time.time()

            results = model(frame)[0]
            img = results.plot()

            end = time.time()
            fps_val = int(1 / (end - start))

            # Count objects
            if results.boxes is not None:
                for cls in results.boxes.cls:
                    label = model.names[int(cls)]
                    counts[name][label] += 1

            # HUD
            cv2.putText(img, name, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)

            cv2.putText(img, f"FPS: {fps_val}", (10, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            y = 120
            for obj, cnt in list(counts[name].items())[:5]:
                cv2.putText(img, f"{obj}:{cnt}",
                            (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1)
                y += 20

            outputs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        # Save only YOLOv8 video
        out_writer.write(cv2.cvtColor(outputs[0], cv2.COLOR_RGB2BGR))

        yield outputs[0], outputs[1], outputs[2], "Processing..."

    cap.release()
    out_writer.release()

    csv_path = save_csv(counts)

    return None, None, None, f"✅ Done\nVideo: {output_video_path}\nCSV: {csv_path}"


def stop_processing():
    global stop_flag
    stop_flag = True
    return "Stopped. CSV saved."


with gr.Blocks() as demo:

    gr.Markdown("<center><h1>Drone Video Analysis with YOLO Models</h1></center>")

    video_input = gr.File(label="Upload Video")

    run_btn = gr.Button("Start Processing")

    with gr.Row():
        out1 = gr.Image(label="YOLOv8")
        out2 = gr.Image(label="YOLOv11")
        out3 = gr.Image(label="YOLOv26")

    stop_btn = gr.Button("Stop")

    status = gr.Textbox(label="Status")

    run_btn.click(
        process_video,
        inputs=video_input,
        outputs=[out1, out2, out3, status]
    )

    stop_btn.click(
        stop_processing,
        outputs=status
    )

demo.launch()