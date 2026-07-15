import os

class Config:
    # Camera
    CAMERA_INDEX = 1
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 480
    FLIP_FRAME = True

    # Hand tracking
    MAX_HANDS = 1
    DETECTION_CONFIDENCE = 0.7
    TRACKING_CONFIDENCE = 0.7

    # Model
    MODEL_NAME = "default"
    TRAINABLE = False

    MODELS_FOLDER = "model"
    MODEL_PATH = os.path.join(MODELS_FOLDER, MODEL_NAME)

    DEFAULT_MODEL_PATH = os.path.join(MODELS_FOLDER, "default")

    MODEL_FILE_NAME = "mlp_model.pt"
    MODEL_FILE_PATH = os.path.join(MODEL_PATH, MODEL_FILE_NAME)
    DEFAULT_MODEL_FILE_PATH = os.path.join(DEFAULT_MODEL_PATH, MODEL_FILE_NAME)

    DICTIONARY_FILE_NAME = "labels.yaml"
    DICTIONARY_FILE_PATH = os.path.join(MODEL_PATH, DICTIONARY_FILE_NAME)
    DEFAULT_DICTIONARY_FILE_PATH = os.path.join(DEFAULT_MODEL_PATH, DICTIONARY_FILE_NAME)

    DATA_FOLDER_NAME = "gestures"
    DATA_FOLDER_PATH = os.path.join(MODEL_PATH, DATA_FOLDER_NAME)
    DEFAULT_DATA_FOLDER_PATH = os.path.join(DEFAULT_MODEL_PATH, DATA_FOLDER_NAME)

    # Control
    CONTROL = True

    # Motion
    PROGRAM_TOGGEL_TIMEOUT = 2500 # milliseconds
    PROGRAM_TOGGEL_THRESHOLD = 100 # milliseconds
    
    MOUSE_MIN_DISTANCE = 10
    MOUSE_MAX_DISTANCE = 150
    MOUSE_SENSITIVITY = 12

    HORIZONTAL_TIMEOUT = 200    # milliseconds
    HORIZONTAL_START_THRESHOLD = 500 # milliseconds
    HORIZONTAL_SENSITIVITY = 0.1

    OPEN_HAND_TIMEOUT = 150     # milliseconds
    INTERVAL_BETWEEN_TABS = 750 # milliseconds

    # UI
    WINDOW_NAME = "Jesture"
    FONT_SCALE = 1
    FONT_COLOR = (255, 127, 0)
