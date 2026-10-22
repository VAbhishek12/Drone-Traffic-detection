from ultralytics import YOLO

def main():
    model = YOLO("yolo26l.pt")

    results = model.train(
        data="data.yaml",
        epochs=100,
        imgsz=800,
        batch=5,                
        device=0,
        workers=4,

        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,            
        warmup_epochs=5,

        weight_decay=0.0005,
        mosaic=1.0,
        mixup=0.1,
        close_mosaic=10,
        amp=True,
        patience=30,
        name="yolo26l_pt"
    )

if __name__ == "__main__":
    main()