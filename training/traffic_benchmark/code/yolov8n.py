from ultralytics import YOLO

def main():
    
    model = YOLO("yolov8n.yaml")   

    # Train
    results = model.train(
        data="data.yaml",
        epochs=150,
        imgsz=1024,
        batch=8,          
        device=0,
        workers=4,
        cache=False,
        
        name="yolov8n"
    )

    # Validate and print metrics 
    metrics = model.val()

    print("\n===== FINAL METRICS =====")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()