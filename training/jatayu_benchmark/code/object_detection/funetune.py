from ultralytics import YOLO

if __name__ == "__main__":
    
    # Load best.pt for fine-tuning (use best weights, not last)
    model = YOLO("C:/Users/abhis/runs/detect/yolov26n_scratch/weights/best.pt")

    results = model.train(
        data="E:/Projects/Object_Detection/data1.yaml",          
        epochs=60,                 
        imgsz=640,                  # Image size
        batch=8,                   # Batch size 
        lr0=0.001,                 # Low initial LR for fine-tuning 
        lrf=0.01,                   # Final LR = lr0 * lrf
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3,            # Warmup epochs
        optimizer="AdamW",          # AdamW works better for fine-tuning
        patience=30,                # Early stopping - stops if no improvement
        save=True,
        save_period=10,             # Save checkpoint every 10 epochs
        plots=True,                 # Save training plots
        val=True,                   # Validate during training
        dropout=0.1,                # Small dropout to avoid overfitting
        device=0,                   # Use GPU if available  
        workers=2,                 # DataLoader workers
        name="yolo_finetune_v1",    # Run name
        exist_ok=True,
        verbose=True
    )

    print("\n====== Fine-tuning Complete ======")
    print(f"Results saved to: {results.save_dir}")
    print(f"Best mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    print(f"Best mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")