
from ultralytics import YOLO

def main():
    model = YOLO("yolo26n.yaml")  

    model.train(
        data="E:/Projects/Object_Detection/data1.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,       
        workers=4,
        cache=False,
        name="yolov26n_640"

    )
if __name__ == "__main__":
    main()
