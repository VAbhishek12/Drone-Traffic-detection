from ultralytics import YOLO

def main():

    model = YOLO("yolo26l.yaml")

    results = model.train(
        data="data.yaml",
        epochs=100,
        imgsz=1024,
        batch=-1,
        device=0,
        workers=4,
        cache=False,

        lr0=0.01,
        lrf=0.1,
        warmup_epochs=5,
        cos_lr=True,

        mosaic=1.0,
        close_mosaic=10,
        mixup=0.05,
        copy_paste=0.05,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        degrees=5.0,

        cls=1.0,
        box=7.5,
        dfl=1.5,

        patience=30,
        save_period=10,
        name="yolo26l"
    )

    # validate BEST model and print metrics  
    best_model = YOLO(results.save_dir / "weights/best.pt")
    metrics = best_model.val()

    print("\n===== FINAL METRICS =====")
    print(f"mAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")

if __name__ == "__main__":
    main()