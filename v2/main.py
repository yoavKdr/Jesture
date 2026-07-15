import cv2
from config import Config
from utils import (Camera, HandTracker, MLP, Control, Motion, Vector2d, LocationlessMotion, TimelessMotion)


camera = Camera()
tracker = HandTracker()
mlp = MLP()
control = Control()

init_motion = LocationlessMotion()
mouse_motion = TimelessMotion()
horizontal_motion = Motion()
open_hand_motion = LocationlessMotion()
close_hand_motion = LocationlessMotion()

def main():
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

                if mlp.valid_label(key):
                    mlp.save_data(key, points)
                
                prediction = mlp.predict_meaning(points)
                
                if Config.CONTROL:
                    prediction_handeler(prediction, hand_landmarks)

                cv2.putText(
                    frame,
                    prediction,
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    Config.FONT_SCALE,
                    Config.FONT_COLOR,
                    2)


        # Show the image
        cv2.imshow(Config.WINDOW_NAME, frame)
        
        if key == ord('`'):
            mlp.train_model()
        elif key == ord(' '):
            break

    camera.release()
    cv2.destroyAllWindows()

def prediction_handeler(prediction, hand_landmarks):
    if prediction == "OK":
        if init_motion.start_time_elapsed() > Config.PROGRAM_TOGGEL_TIMEOUT and init_motion.time_elapsed() < Config.PROGRAM_TOGGEL_THRESHOLD:
            init_motion.active = not init_motion.active
            init_motion.reset()
            print(f"Program {'activated' if init_motion.active else 'deactivated'}")
        elif init_motion.time_elapsed() > Config.PROGRAM_TOGGEL_THRESHOLD:
            init_motion.reset()
        else:
            init_motion.update()

    if not init_motion.active:
        return
    
    if prediction == "Point":
        pointing_finger = tracker.pointing_finger_location(hand_landmarks)
        mouse_motion.update(pointing_finger)
        if mouse_motion.distance() > Config.MOUSE_MAX_DISTANCE:
            mouse_motion.reset(pointing_finger)
        else:
            target = control.current_pos + (mouse_motion.current_pos - mouse_motion.last_pos) * Config.MOUSE_SENSITIVITY
            control.set_target(target)

        if control.mouse_left_down:
            control.left_up()
        if control.mouse_right_down:
            control.right_up()
        if control.alt_down:
            control.exit_alt()

    elif prediction == "2FingerPoint":
        pointing_finger = tracker.pointing_finger_location(hand_landmarks)
        mouse_motion.update(pointing_finger)
        if mouse_motion.distance() > Config.MOUSE_MAX_DISTANCE:
            mouse_motion.reset(pointing_finger)
        else:
            target = control.current_pos + (mouse_motion.current_pos - mouse_motion.last_pos) * Config.MOUSE_SENSITIVITY
            control.set_target(target)

        if not control.mouse_left_down:
            control.left_down()

    elif prediction == "2RockAndRoll":
        pointing_finger = tracker.pointing_finger_location(hand_landmarks)
        mouse_motion.update(pointing_finger)
        if mouse_motion.distance() > Config.MOUSE_MAX_DISTANCE:
            mouse_motion.reset(pointing_finger)
        else:
            target = control.current_pos + (mouse_motion.current_pos - mouse_motion.last_pos) * Config.MOUSE_SENSITIVITY
            control.set_target(target)
        
        if not control.mouse_right_down:
            control.right_down()

    elif prediction == "Horizontal":
        if horizontal_motion.active and horizontal_motion.time_elapsed() < Config.HORIZONTAL_TIMEOUT:
            pointing_finger = tracker.pointing_finger_location(hand_landmarks)
            target = control.screen_transform(pointing_finger)

            horizontal_motion.update(target)
            distance = horizontal_motion.current_pos.y - horizontal_motion.last_pos.y

            if distance > 0:
                for _ in range(int(distance * Config.HORIZONTAL_SENSITIVITY)):
                    control.volume_down()
            elif distance < 0:
                for _ in range(int(abs(distance) * Config.HORIZONTAL_SENSITIVITY)):
                    control.volume_up()
        elif horizontal_motion.time_elapsed() > Config.HORIZONTAL_TIMEOUT:
            horizontal_motion.active = False
            horizontal_motion.time_reset()
        elif not horizontal_motion.active and horizontal_motion.start_time_elapsed() > Config.HORIZONTAL_START_THRESHOLD:
            horizontal_motion.active = True
        else:
            horizontal_motion.time_update()

    elif prediction == "OpenHand":
        if not open_hand_motion.active:
            open_hand_motion.active = True
        elif close_hand_motion.active:
            control.exit_alt()
            open_hand_motion.reset()
            close_hand_motion.active = False
        else:
            open_hand_motion.update()

    elif prediction == "CloseHand":
        if (not close_hand_motion.active) and (open_hand_motion.active) and (open_hand_motion.time_elapsed() < Config.OPEN_HAND_TIMEOUT):
            control.enter_alt()
            open_hand_motion.active = False
            close_hand_motion.active = True
        elif close_hand_motion.active:
            if close_hand_motion.start_time_elapsed() > Config.INTERVAL_BETWEEN_TABS:
                control.tab()
                close_hand_motion.reset()
            else:
                close_hand_motion.update()


if __name__ == "__main__":
    main()
