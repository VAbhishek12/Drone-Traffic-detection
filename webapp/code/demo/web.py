import os
import cv2
import time
import gradio as gr
from ultralytics import YOLO

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

model_v8 = YOLO(os.path.join(MODEL_DIR, "YOLO8.pt"))
model_v11 = YOLO(os.path.join(MODEL_DIR, "YOLO11.pt"))
model_v26 = YOLO(os.path.join(MODEL_DIR, "YOLO26.pt"))

models = [
    (model_v8, "YOLOv8"),
    (model_v11, "YOLOv11"),
    (model_v26, "YOLOv26")
]



def process_video(video_path):

    import time
    time.sleep(1)

    cap = cv2.VideoCapture(video_path)

    while True:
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
            fps = 1 / (end - start)

            # HUD
            cv2.rectangle(img, (10, 10), (220, 60), (255, 0, 255), -1)
            cv2.putText(img, name,
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)

            cv2.rectangle(img, (10, 70), (220, 120), (0, 255, 255), -1)
            cv2.putText(img, f"FPS: {int(fps)}",
                        (20, 105), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 2)

            outputs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        #  return 3 outputs
        yield outputs[0], outputs[1], outputs[2]

    cap.release()


with gr.Blocks() as demo:

    gr.Markdown("<center><h1>Drone Video Analysis with YOLO Models</h1></center>")

    with gr.Row():
        video_input = gr.Video(label="Input Video")
    
    run_btn = gr.Button("▶ Start Detection") 

    with gr.Row():
        out1 = gr.Image(label="YOLOv8")
        out2 = gr.Image(label="YOLOv11")
        out3 = gr.Image(label="YOLOv26")

    

    run_btn.click(
        process_video,
        inputs=video_input,
        outputs=[out1, out2, out3]   
    )

demo.launch(share=True)