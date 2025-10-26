import cv2
import os
import time
import logging
from datetime import datetime

# Setup logging
logging.basicConfig(
    filename='face_detection.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)


class FaceDetector:
    def __init__(self, cascade_path=None, save_snapshots=True, snapshot_dir="snapshots"):
        self.cascade_path = cascade_path or cv2.data.haarcascades + \
            'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(self.cascade_path)
        self.save_snapshots = save_snapshots
        self.snapshot_dir = snapshot_dir
        self._ensure_snapshot_dir()

    def _ensure_snapshot_dir(self):
        if self.save_snapshots and not os.path.exists(self.snapshot_dir):
            os.makedirs(self.snapshot_dir)
            logging.info(f"Created snapshot directory: {self.snapshot_dir}")

    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5)
        return faces

    def draw_faces(self, frame, faces):
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        return frame

    def save_snapshot(self, frame, faces):
        if not self.save_snapshots or len(faces) == 0:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(self.snapshot_dir, f"snapshot_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        logging.info(f"Saved snapshot: {filename}")

