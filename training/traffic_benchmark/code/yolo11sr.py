from ultralytics import YOLO

def main():
    # Resume from where it stopped
    model = YOLO("/data/Dataset1/runs/detect/yolo11s/weights/last.pt")

    results = model.train(
        data="data.yaml",
        resume=True         
    )

    best_model = YOLO(results.save_dir / "weights/best.pt")
    metrics = best_model.val()

    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")

if __name__ == "__main__":
    main()