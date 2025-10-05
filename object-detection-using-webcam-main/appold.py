# pip install ultralytics opencv-python

import cv2
from ultralytics import YOLO

# Load YOLO model (make sure the file exists or use a pretrained one e.g. "yolov8n.pt")
model = YOLO('yolov8n.pt')  
print(model.names)

# Open webcam
webcamera = cv2.VideoCapture(0)

while True:
    success, frame = webcamera.read()
    if not success:
        break

    # Run prediction (change to model.track if you want ID tracking with a tracker file)
    results = model.predict(frame, classes=0, conf=0.8, imgsz=480)

    # Count detected objects
    total = len(results[0].boxes) if results and len(results[0].boxes) > 0 else 0

    # Display count
    cv2.putText(frame, f"Total: {total}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    # Show YOLO-annotated frame
    cv2.imshow("Live Camera", results[0].plot())

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

webcamera.release()
cv2.destroyAllWindows()
