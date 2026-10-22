
from ultralytics import YOLO


def main():

    
    model = YOLO("runs/detect/yolov8n/weights/last.pt")
    model.train(resume=True)


if __name__ == "__main__":
    main()

