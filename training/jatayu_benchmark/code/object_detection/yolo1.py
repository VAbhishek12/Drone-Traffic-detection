import time
from tracemalloc import start
from ultralytics import YOLO


def main():
    start = time.perf_counter() 
    
    model = YOLO(" C:/Users/abhis/runs/detect/yolov26n_640/weights/last.pt")
    model.train(resume=True)

    end = time.perf_counter()
    print(f"\nTotal Training Time: {end - start:.2f} seconds")

if __name__ == "__main__":
    main()

