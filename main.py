import cv2
import logging
import time
from face_detector import FaceDetector
from utils import calculate_fps, display_fps


def main():
    detector = FaceDetector()
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        logging.error("Webcam not accessible.")
        print("Error: Webcam not accessible.")
        return

    logging.info("Starting face detection...")
    print("Press 'q' to quit.")

    while True:
        start_time = time.time()
        ret, frame = cap.read()

        if not ret:
            logging.warning("Failed to read frame from webcam.")
            continue

        faces = detector.detect_faces(frame)
        frame = detector.draw_faces(frame, faces)
        detector.save_snapshot(frame, faces)

        end_time = time.time()
        fps = calculate_fps(start_time, end_time)
        display_fps(frame, fps)

        cv2.imshow("Advanced Face Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            logging.info("Quitting face detection.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
