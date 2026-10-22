from ultralytics import YOLO

def main():

    model = YOLO("yolo26s.pt") 

    results = model.train(
        data="data.yaml",
        epochs=70,
        imgsz=800,
        batch=-1,
        device=0,
        workers=8,
        cache=False,

        lr0=0.01,
        lrf=0.1,
        cos_lr=True,
        warmup_epochs=5,

        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,

        flipud=0.5,
        fliplr=0.5,
        degrees=10.0,

        multi_scale=False, 

        patience=20,
        save_period=10,
        name="yolo26spt"
    )


if __name__ == "__main__":
    main()