import cv2

def calculate_fps(start_time, end_time):
    return round(1 / (end_time - start_time), 2)

def display_fps(frame, fps):
    cv2.putText(frame, f"FPS: {fps}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
