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
    PATH_SINGS_DATA = "data\signs"
    PATH_MODEL_DATA = "data\model"
    MODEL_VERSION = 7
    MODEL_NAME = "mlp_model.pt"
    PATH_LABELS = "data\model\labels.yaml"

    # UI
    WINDOW_NAME = "Hand Control"
    FONT_SCALE = 1
    FONT_COLOR = (127, 127, 0)
