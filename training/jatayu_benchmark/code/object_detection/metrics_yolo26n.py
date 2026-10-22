


from ultralytics import YOLO
from multiprocessing import freeze_support
import pandas as pd
import matplotlib.pyplot as plt
import os


def evaluate_model(model_path):
    print("\n🚀 Loading model...")
    model = YOLO(model_path)

    print("\n📊 Running validation...")
    metrics = model.val(workers=0)   

    
    results = {
        "Precision": metrics.box.p,
        "Recall": metrics.box.r,
        "mAP50": metrics.box.map50,
        "mAP50-95": metrics.box.map
    }

    print("\n========== 📊 Overall Metrics ==========\n")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")

    
    print("\n========== 📊 Per-Class mAP50 ==========\n")
    class_maps = metrics.box.maps
    for i, val in enumerate(class_maps):
        print(f"Class {i}: {val:.4f}")

    
    df = pd.DataFrame([results])
    df.to_csv("final_metrics.csv", index=False)
    print("\n💾 Saved metrics to final_metrics.csv")

    
    plt.figure()
    plt.bar(results.keys(), results.values())
    plt.title("Model Performance Metrics")
    plt.ylabel("Score")
    plt.xlabel("Metrics")
    plt.show()

    return results


def plot_training_history(results_csv_path):
    if not os.path.exists(results_csv_path):
        print("\n⚠️ results.csv not found!")
        return

    df = pd.read_csv(results_csv_path)

    # mAP plot
    plt.figure()
    plt.plot(df['metrics/mAP50(B)'], label='mAP50')
    plt.plot(df['metrics/mAP50-95(B)'], label='mAP50-95')
    plt.legend()
    plt.title("mAP over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.show()

    # Precision / Recall
    plt.figure()
    plt.plot(df['metrics/precision(B)'], label='Precision')
    plt.plot(df['metrics/recall(B)'], label='Recall')
    plt.legend()
    plt.title("Precision & Recall")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.show()

    # Loss plot
    plt.figure()
    plt.plot(df['train/box_loss'], label='Box Loss')
    plt.plot(df['train/cls_loss'], label='Cls Loss')
    plt.plot(df['train/dfl_loss'], label='DFL Loss')
    plt.legend()
    plt.title("Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.show()


def main():
    # 🔹 Change this path if needed
    model_path = "C:/Users/abhis/runs/detect/yolov26n_scratch/weights/best.pt"
    results_csv_path = "C:/Users/abhis/runs/detect/yolov26n_scratch/results.csv"

    # Evaluate model
    evaluate_model(model_path)

    # Plot training history
    plot_training_history(results_csv_path)


# 🔥 IMPORTANT for Windows
if __name__ == "__main__":
    freeze_support()
    main()