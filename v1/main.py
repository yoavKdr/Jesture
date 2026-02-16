import cv2
from config import Config
from utils import (Camera, HandTracker,
                   FileControl, DataSaver, MLP)

def main():
    camera = Camera()
    tracker = HandTracker()
    mlp = MLP()
    mlp.load_model()

    while True:
        ret, frame = camera.read()
        if not ret:
            raise RuntimeError("Failed to grab the fram")

        key = cv2.waitKey(1) & 0xFF

        if Config.FLIP_FRAME:
            frame = cv2.flip(frame, 1)
            
        results = tracker.process(frame)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                tracker.draw(frame, hand_landmarks)
                
                points = tracker.points(hand_landmarks)

                if DataSaver.valid_sign_key(key):
                    DataSaver.sign(key, points)
                
                if True:
                    prediction = mlp.predict(points)

                    cv2.putText(
                        frame,
                        prediction,
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        Config.FONT_SCALE,
                        Config.FONT_COLOR,
                        2
                    )

        # Show the image
        cv2.imshow(Config.WINDOW_NAME, frame)
        
        if key == ord('`'):
            mlp.train_model()
        elif key == ord(' '):
            break

    camera.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
