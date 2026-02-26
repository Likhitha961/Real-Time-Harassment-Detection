from ultralytics import YOLO

# Load pretrained YOLOv8 nano model
model = YOLO("yolov8n.pt")

# Train the model
model.train(
    data="./yolo/data.yaml",
    epochs=30,
    imgsz=640,
    batch=16,
    device='cpu'   # change to 0 if you have NVIDIA GPU
)