import cv2
import numpy as np
import json
import os

class Calibration:
    def __init__(self, save_file="calibration_points.json"):
        self.points = []
        self.save_file = save_file

    def click_event(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 4:
                self.points.append((x, y))
                print(f"Point {len(self.points)}: {x}, {y}")

    def calibrate(self, frame):
        """
        Opens a window for the user to click 4 calibration points.
        """
        print("Click 4 points in order on the video frame.")
        clone = frame.copy()
        cv2.imshow("Calibration", clone)
        cv2.setMouseCallback("Calibration", self.click_event)

        while True:
            temp_frame = frame.copy()
            for p in self.points:
                cv2.circle(temp_frame, p, 5, (0, 0, 255), -1)
            cv2.imshow("Calibration", temp_frame)

            if len(self.points) >= 4:
                break
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                break

        cv2.destroyAllWindows()

        if len(self.points) == 4:
            self.save_points()
            print(f"Calibration points saved to {self.save_file}")
        else:
            print("Calibration failed. Not enough points selected.")

        return np.array(self.points, dtype="float32")

    def save_points(self):
        with open(self.save_file, "w") as f:
            json.dump(self.points, f)

    def load_points(self):
        if os.path.exists(self.save_file):
            with open(self.save_file, "r") as f:
                self.points = json.load(f)
            return np.array(self.points, dtype="float32")
        else:
            print("No saved calibration points found.")
            return None
