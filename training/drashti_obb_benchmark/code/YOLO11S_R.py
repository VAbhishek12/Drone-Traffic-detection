from ultralytics import YOLO
from pathlib import Path

def main():
    # Resume from where it stopped
    model = YOLO("/data/DRASHTI_HAOBB/runs/obb/DRASHTI_v11_Scratch/weights/last.pt")
    results = model.train(
        data="Data.yaml", 
        resume=True
    )

    # Get plots + confusion matrix
    best_model = YOLO(Path(results.save_dir) / "weights/best.pt")
    metrics = best_model.val(
        data="Data.yaml",
        imgsz=1024,
        plots=True,        
        save_json=True
    )

    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")

if __name__ == "__main__":
    main()