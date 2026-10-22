from ultralytics import YOLO

def main():

    model = YOLO("/data/Dataset1/runs/detect/yolo11s/weights/best.pt")

    results = model.train(
        data="data.yaml",
        epochs=10,              
        imgsz=1024,            # high resolution
        lr0=0.0005,            
        batch=-1,
        device=0,
        workers=8,
        cache=False,
        cos_lr=True,
        patience=5,            # stop early if no improvement
        name="yolo11s_final_finetune"
    )

    # ?? Step 3: Load BEST checkpoint from this run
    best_model = YOLO(results.save_dir / "weights/best.pt")

    # ?? Step 4: Final evaluation
    metrics = best_model.val()

    print("\n===== FINAL METRICS =====")
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")


if __name__ == "__main__":
    main()
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
      