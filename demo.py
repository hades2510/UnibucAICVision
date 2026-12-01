import cv2
from ultralytics import YOLO

model = YOLO("yolo26n.pt")
video = cv2.VideoCapture("street.mp4")
paused = False
try:
    while True:
        if not paused:
            ok, frame = video.read()
            if not ok:
                break
            result = model(frame, conf=0.35, verbose=False)[0]
            cv2.imshow("Detections", result.plot())

        key = cv2.waitKey(0 if paused else 1) & 0xFF
        if key == ord(" "):
            paused = not paused
        elif key == ord("q"):
            break
finally:
    video.release()
    cv2.destroyAllWindows()
