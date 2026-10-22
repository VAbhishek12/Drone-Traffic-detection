from ultralytics import YOLO
import os
import time
from datetime import timedelta

def main():

    print("=" * 60)
    print(" DRASHTI YOLO26s-OBB RESUME TRAINING")
    print("=" * 60)

    training_start = time.time()

    # Path to last checkpoint
    ckpt_path = "runs/obb/DRASHTI_YOLO26_Scratch/weights/last.pt"

    # Load checkpoint
    model = YOLO(ckpt_path)

    # Resume training from last.pt
    results = model.train(
        resume=True
    )

    training_end = time.time()

    total_seconds = training_end - training_start
    hours = int(total_seconds // 3600)
    minutes = int((total_seconds % 3600) // 60)
    seconds = int(total_seconds % 60)

    print("\n" + "=" * 60)
    print("   TRAINING COMPLETE")
    print("=" * 60)
    print(f"Resume Time       : {hours}h {minutes}m {seconds}s")
    print("=" * 60)

    print("\nRunning Final Validation...")

    save_dir = str(results.save_dir)
    best_model_path = os.path.join(save_dir, "weights", "best.pt")

    best_model = YOLO(best_model_path)

    metrics = best_model.val(
        data="Data.yaml",
        imgsz=1024,
        plots=True
    )

    print("\n" + "=" * 60)
    print("   FINAL MODEL PERFORMANCE")
    print("=" * 60)
    print(f"mAP50      : {metrics.box.map50:.4f}")
    print(f"mAP50-95   : {metrics.box.map:.4f}")
    print(f"Precision  : {metrics.box.mp:.4f}")
    print(f"Recall     : {metrics.box.mr:.4f}")
    print("=" * 60)
    print(f"Best Model : {best_model_path}")
    print("=" * 60)

    log_path = os.path.join(save_dir, "resume_training_log.txt")

    with open(log_path, "w") as f:
        f.write("DRASHTI YOLO26s-OBB Resume Training\n")
        f.write(f"Checkpoint : {ckpt_path}\n")
        f.write(f"Resume Time: {hours}h {minutes}m {seconds}s\n")
        f.write(f"mAP50      : {metrics.box.map50:.4f}\n")
        f.write(f"mAP50-95   : {metrics.box.map:.4f}\n")
        f.write(f"Precision  : {metrics.box.mp:.4f}\n")
        f.write(f"Recall     : {metrics.box.mr:.4f}\n")

    print(f"\nLog saved to: {log_path}")

if __name__ == "__main__":
    main()