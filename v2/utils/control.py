from .vectors import Vector2d
from config import Config
import ctypes
import ctypes.wintypes

class Control:
    mouse_left_down: bool
    mouse_right_down: bool
    alt_down: bool

    MOUSEEVENTF_LEFTDOWN    = 0x0002
    MOUSEEVENTF_LEFTUP      = 0x0004
    MOUSEEVENTF_RIGHTDOWN   = 0x0008
    MOUSEEVENTF_RIGHTUP     = 0x0010

    VK_VOLUME_MUTE = 0xAD
    VK_VOLUME_DOWN = 0xAE
    VK_VOLUME_UP   = 0xAF

    KEYEVENTF_KEYUP = 0x0002
    VK_LWIN  = 0x5B
    VK_D     = 0x44
    VK_MENU  = 0x12   # Alt
    VK_TAB   = 0x09

    def __init__(self, smoothing: float = 0.2):
        self.user32 = ctypes.windll.user32
        self.smoothing = smoothing

        # Get screen size
        self.screen_width = self.user32.GetSystemMetrics(0)
        self.screen_height = self.user32.GetSystemMetrics(1)

        # Get current cursor position
        pt = ctypes.wintypes.POINT()
        self.user32.GetCursorPos(ctypes.byref(pt))
        self.current_pos = Vector2d(pt.x, pt.y)
        self.target_pos = Vector2d(pt.x, pt.y)

        self.mouse_left_down = False
        self.mouse_right_down = False
        self.alt_down = False
        
    # screen
    def screen_transform(self, pos: Vector2d):
        x = int(pos.x / Config.FRAME_WIDTH * self.screen_width)
        y = int(pos.y / Config.FRAME_HEIGHT * self.screen_height)
        return Vector2d(x, y)

    def screen_up_side(self, pos: Vector2d):
        y = pos.y / Config.FRAME_HEIGHT
        return y
    
    def screen_right_side(self, pos: Vector2d):
        x = pos.x / Config.FRAME_WIDTH
        return x


    # mouse control
    def set_target(self, pos: Vector2d):
        if self.current_pos.distance_to(pos) < Config.MOUSE_MIN_DISTANCE:
            return

        self.target_pos = pos
        self.update()

    def update(self):
        self.current_pos = self.current_pos.lerp(self.target_pos, self.smoothing)

        self.current_pos.x = max(0, min(self.screen_width - 1, int(self.current_pos.x)))
        self.current_pos.y = max(0, min(self.screen_height - 1, int(self.current_pos.y)))

        self.user32.SetCursorPos(int(self.current_pos.x), int(self.current_pos.y))
    

    # mouse clicks
    def left_click(self):
        self.user32.mouse_event(self.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        self.user32.mouse_event(self.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)

    def left_down(self):
        self.user32.mouse_event(self.MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
        self.mouse_left_down = True

    def left_up(self):
        self.user32.mouse_event(self.MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
        self.mouse_left_down = False

    def right_click(self):
        self.user32.mouse_event(self.MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        self.user32.mouse_event(self.MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)

    def right_down(self):
        self.user32.mouse_event(self.MOUSEEVENTF_RIGHTDOWN, 0, 0, 0, 0)
        self.mouse_right_down = True

    def right_up(self):
        self.user32.mouse_event(self.MOUSEEVENTF_RIGHTUP, 0, 0, 0, 0)
        self.mouse_right_down = False


    # volume control
    def volume_up(self):
        self.user32.keybd_event(self.VK_VOLUME_UP, 0, 0, 0)

    def volume_down(self):
        self.user32.keybd_event(self.VK_VOLUME_DOWN, 0, 0, 0)

    def volume_mute(self):
        self.user32.keybd_event(self.VK_VOLUME_MUTE, 0, 0, 0)


    # keyboard control
    def key_down(self, vk):
        self.user32.keybd_event(vk, 0, 0, 0)

    def key_up(self, vk):
        self.user32.keybd_event(vk, 0, self.KEYEVENTF_KEYUP, 0)

    def show_desktop(self):
        self.key_down(self.VK_LWIN)  # Win
        self.key_down(self.VK_D)  # D
        self.key_up(self.VK_D)
        self.key_up(self.VK_LWIN)

    def enter_alt(self):
        self.key_down(self.VK_MENU)
        self.alt_down = True

    def exit_alt(self):
        self.key_up(self.VK_MENU)
        self.alt_down = False

    def tab(self):
        self.key_down(self.VK_TAB)
        self.key_up(self.VK_TAB)