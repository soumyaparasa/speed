from ultralytics import YOLO

class VehicleDetector:
    def __init__(self, weights="yolov8n.pt"):
        self.model = YOLO(weights)

    def detect(self, frame):
        results = self.model(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls_id = int(box.cls)
            conf = float(box.conf)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            if cls_id in [2, 3, 5, 7]:  # car, motorcycle, bus, truck
                detections.append((x1, y1, x2, y2, conf))
        return detections
