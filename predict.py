from ultralytics import YOLO
import cv2 

model = YOLO("runs/detect/train3/weights/best.pt")

results = model.predict(
    source="yolo/images/train/vlcsnap-2022-04-26-14h52m20s759.png",  # put your test image
    imgsz=416,
    conf=0.5,
)
# Show result manually
annotated_frame = results[0].plot()
cv2.imshow("Prediction", annotated_frame)
cv2.waitKey(0)   # waits until you press a key
cv2.destroyAllWindows()