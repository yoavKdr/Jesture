import cv2
import mediapipe as mp
from config import Config
from .vectors import Vector2d

class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils

        self.hands = self.mp_hands.Hands(
            max_num_hands=Config.MAX_HANDS,
            min_detection_confidence=Config.DETECTION_CONFIDENCE,
            min_tracking_confidence=Config.TRACKING_CONFIDENCE)

    def process(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.hands.process(rgb)

    def draw(self, frame, hand_landmarks):
        self.mp_draw.draw_landmarks(
            frame,
            hand_landmarks,
            self.mp_hands.HAND_CONNECTIONS)

    def points(self, hand_landmarks): 
        points = []

        for lm in hand_landmarks.landmark:
            x = int(lm.x * Config.FRAME_WIDTH)
            y = int(lm.y * Config.FRAME_HEIGHT)
            points.extend([x, y])
        
        return points
    
    def pointing_finger_location(self, hand_landmarks):
        index_tip = hand_landmarks.landmark[
            self.mp_hands.HandLandmark.INDEX_FINGER_TIP
        ]

        x = int(index_tip.x * Config.FRAME_WIDTH)
        y = int(index_tip.y * Config.FRAME_HEIGHT)

        return Vector2d(x, y)
