from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

vehicle_classes = [2, 3, 5, 7]  # car, bike, bus, truck

def detect_vehicles(frame):
    results = model(frame)[0]

    vehicle_count = 0
    emergency = False

    for box in results.boxes:
        cls = int(box.cls[0])

        if cls in vehicle_classes:
            vehicle_count += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

            # Emergency (basic demo logic)
            if cls == 5:  
                emergency = True

    return vehicle_count, frame, emergency