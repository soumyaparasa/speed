import cv2

def draw_boxes(frame, detections, speeds):
    for i, (x1, y1, x2, y2, conf) in enumerate(detections):
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        if i < len(speeds):
            cv2.putText(frame, f"{speeds[i]:.1f} km/h", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame
