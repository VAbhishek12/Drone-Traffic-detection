from ultralytics import YOLO

def main():
    model = YOLO("yolo11s.yaml")  
    
    results = model.train(
        data="data.yaml",
        epochs=150,
        imgsz=800,
        batch=-1,
        device=0,
        workers=4,

        lr0=0.001,
        lrf=0.1,           # fixed
        cos_lr=True,
        warmup_epochs=5,

        mosaic=1.0,
        mixup=0.0,
        copy_paste=0.3,
        flipud=0.5,
        fliplr=0.5,
        degrees=180.0,

        cls=1.2,
        # patience=30,
        name="yolo11s_scratch"
    )

if __name__ == "__main__":
    main()