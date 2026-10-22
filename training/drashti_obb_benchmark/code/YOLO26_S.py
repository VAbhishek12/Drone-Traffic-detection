from ultralytics import YOLO
import os
import time
from datetime import timedelta

def main():
    
    print("="*50)
    print("  DRISTI YOLOv11s-OBB Training from Scratch")
    print("="*50)
    
    training_start = time.time()  

    model = YOLO("yolo26s-obb.yaml")

    results = model.train(
        data="Data.yaml",  
        epochs=150,
        imgsz=1024,
        batch=2,

        device=0,
        workers=4,

        degrees=180.0,
        mosaic=1.0,
        fliplr=0.5,
        copy_paste=0.3,
        mixup=0.2,

        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=3.0,
        patience=30,
        save_period=20,
        name="DRASHTI_YOLO26_Scratch",
        plots=True,        
    )

    training_end = time.time()  
    # -- Training time breakdown ------------------------------
    total_seconds = training_end - training_start
    td = timedelta(seconds=int(total_seconds))
    hours   = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)

    print("\n" + "="*50)
    print("  TRAINING COMPLETE")
    print("="*50)
    print(f"  Total Training Time : {hours}h {minutes}m {seconds}s")
    print(f"  Per-epoch average   : {total_seconds/results.epoch:.1f} sec/epoch")
    print(f"  Epochs completed    : {results.epoch} / 150")
    print("="*50)

    # Validation
    print("\nRUNNING FINAL VALIDATION...")

    best_model_path = os.path.join(str(results.save_dir), "weights", "best.pt")
    best_model = YOLO(best_model_path)

    metrics = best_model.val(
        data="/data/DRASHTI_HAOBB/Data.yaml",
        imgsz=1024,      
        plots=True,      
    )

    # Final metrics 
    print("\n" + "="*50)
    print("  FINAL MODEL PERFORMANCE  (DRISTI - 14 classes)")
    print("="*50)
    print(f"  mAP50      : {metrics.box.map50:.4f}")
    print(f"  mAP50-95   : {metrics.box.map:.4f}")
    print(f"  Precision  : {metrics.box.mp:.4f}")
    print(f"  Recall     : {metrics.box.mr:.4f}")
    print("="*50)
    print(f"  Weights    : {best_model_path}")
    print(f"  Val plots  : {results.save_dir}/val/")
    print("="*50)

    # Save timing log 
    log_path = os.path.join(str(results.save_dir), "training_time.txt")
    with open(log_path, "w") as f:
        f.write(f"Model         : yolo11s-obb\n")
        f.write(f"Dataset       : DRISTI (14 classes, 27577 images)\n")
        f.write(f"Epochs        : {results.epoch} / 150\n")
        f.write(f"Total time    : {hours}h {minutes}m {seconds}s\n")
        f.write(f"Sec/epoch avg : {total_seconds/results.epoch:.1f}\n")
        f.write(f"mAP50         : {metrics.box.map50:.4f}\n")
        f.write(f"mAP50-95      : {metrics.box.map:.4f}\n")
    print(f"\n  Timing log saved to: {log_path}")

if __name__ == "__main__":
    main()