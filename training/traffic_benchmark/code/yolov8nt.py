
from ultralytics import YOLO


def main():

    
    model = YOLO("/data/Dataset1/runs/detect/yolov8n/weights/last.pt")
    model.train(resume=True)


if __name__ == "__main__":
    main()

