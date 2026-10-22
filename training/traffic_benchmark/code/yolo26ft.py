from ultralytics import YOLO

def main():

    model = YOLO("/data/Dataset1/runs/detect/yolo26spt2/weights/best.pt")

    results = model.train(
        data="data.yaml",

        epochs=20,                 
        imgsz=1024,            
        batch=-1,
        workers=4,

        optimizer="AdamW",        
        lr0=0.0003,               
        momentum=0.937,
        weight_decay=0.0005,

        lrf=0.01,
        cos_lr=True,
        warmup_epochs=2,

        mosaic=0.3,
        close_mosaic=3,
        mixup=0.0,
        copy_paste=0.2,

        flipud=0.5,
        fliplr=0.5,
        degrees=5.0,

        perspective=0.0,
        shear=0.0,

        patience=3,
        save_period=5,
        device=0,
        amp=True,
        cache=False,

        name="yolo26s_ft_1024"
    )

    print("? Fine-tuning completed!")


if __name__ == "__main__":
    main()