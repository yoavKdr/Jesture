import cv2
from config import Config

class Camera:
    def __init__(self, width = Config.FRAME_WIDTH, height = Config.FRAME_HEIGHT):
        self.cap = cv2.VideoCapture(Config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        if not self.cap.isOpened():
            raise RuntimeError("Cannot open camera")

    def read(self):
        return self.cap.read()

    def release(self):
        self.cap.release()
