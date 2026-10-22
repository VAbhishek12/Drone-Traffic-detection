import os
from ultralytics import YOLO

def main():
  
    model = YOLO("yolov8s-obb.yaml") 

   
    results = model.train(
       
        data="Data.yaml",     
        epochs=150,            
        imgsz=1024,             
        batch=-1,              
        
        
        device=0,               
        workers=8,              
        
       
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
        name="DRASHTI_ V8_Scratch",
    )

   
    print("\n" + "="*50)
    print("TRAINING COMPLETE. RUNNING FINAL VALIDATION...")
    print("="*50)
    
    # Load the best performing weights
    best_model_path = os.path.join(results.save_dir, "weights", "best.pt")
    best_model = YOLO(best_model_path)
    
    # Run validation on the 'val' split defined in Data.yaml
    metrics = best_model.val()

    # Print key metrics
    print("\n" + "="*40)
    print("   FINAL MODEL PERFORMANCE METRICS")
    print("="*40)
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print("="*40)
    print(f"Results saved to: {results.save_dir}")

if __name__ == "__main__":
    main()