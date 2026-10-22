from ultralytics import YOLO

def main():
    
   
    model = YOLO("yolo11s.pt") 

    results = model.train(
        
        data="data.yaml", 
        
        epochs=100,
        imgsz=800,               # Keep it high for aerial objects
        batch=-1,                # Auto batch size based on GPU
        device=0,
        
        
        lr0=0.001,              # Low LR is MANDATORY for small batches
        lrf=0.01,
        cos_lr=True,
        warmup_epochs=5,

    
        mosaic=1.0,
        mixup=0.0,              # Set to 0 for now to keep it stable
        copy_paste=0.3,         # Helps with your 8.9x imbalance
        flipud=0.5,             # Vertical flip (essential for aerial)
        fliplr=0.5,             # Horizontal flip
        degrees=180.0,          # Full rotation (essential for aerial)
        
        cls=1.2,                # Boost the importance of the class label
        patience=30,
        name="yolo11s_pt"
    )

if __name__ == "__main__":
    main()