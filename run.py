import cv2
import numpy as np
import argparse
import time
import json
from ultralytics import YOLO

# Load calibration data if exists
def load_calibration(calib_file="calibration.json"):
    try:
        with open(calib_file, "r") as f:
            data = json.load(f)
            return data["scale_factor"]
    except:
        print("⚠ No calibration file found. Using default scale factor.")
        return 0.35  # meters per pixel (adjust this for accuracy)

# Simple centroid tracker
class CentroidTracker:
    def __init__(self):
        self.objects = {}
        self.speeds = {}
        self.last_positions = {}
        self.last_time = {}

    def update(self, detections):
        current_time = time.time()
        updated_objects = {}
        for det in detections:
            (x1, y1, x2, y2) = det
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # Find closest previous object
            obj_id = None
            min_dist = float("inf")
            for oid, pos in self.last_positions.items():
                dist = np.linalg.norm(np.array(pos) - np.array((cx, cy)))
                if dist < min_dist and dist < 20:  # max movement threshold
                    min_dist = dist
                    obj_id = oid

            if obj_id is None:
                obj_id = len(self.objects) + 1

            updated_objects[obj_id] = (cx, cy)

            # Speed calculation
            if obj_id in self.last_positions:
                dist_pixels = np.linalg.norm(np.array((cx, cy)) - np.array(self.last_positions[obj_id]))
                dt = current_time - self.last_time[obj_id]
                speed_m_s = (dist_pixels * SCALE_FACTOR) / dt
                speed_kmh = speed_m_s * 3.6
                self.speeds[obj_id] = round(speed_kmh, 1)

            self.last_positions[obj_id] = (cx, cy)
            self.last_time[obj_id] = current_time

        self.objects = updated_objects
        return self.objects, self.speeds

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    SCALE_FACTOR = load_calibration()  # meters per pixel

    model = YOLO(args.weights)

    cap = cv2.VideoCapture(args.video)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(args.output, fourcc, 30.0,
                          (int(cap.get(3)), int(cap.get(4))))

    tracker = CentroidTracker()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, verbose=False)[0]
        detections = []
        for box in results.boxes:
            cls = int(box.cls)
            if cls in [2, 3, 5, 7]:  # car, motorcycle, bus, truck
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                detections.append((x1, y1, x2, y2))

        objects, speeds = tracker.update(detections)

        for obj_id, (cx, cy) in objects.items():
            for det in detections:
                x1, y1, x2, y2 = det
                if int((x1 + x2) / 2) == cx and int((y1 + y2) / 2) == cy:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    speed = speeds.get(obj_id, 0)
                    if speed > 0:
                        cv2.putText(frame, f"{speed} km/h", (int(x1), int(y1) - 10),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        out.write(frame)
        cv2.imshow("Speed Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
