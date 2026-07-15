from .vectors import Vector2d
import time

class Motion:
    start_pos: Vector2d
    last_pos: Vector2d
    current_pos: Vector2d
    
    start_time: float
    last_time: float

    active: bool

    def __init__(self):
        self.start_pos = Vector2d(0, 0)
        self.last_pos = Vector2d(0, 0)
        self.current_pos = Vector2d(0, 0)

        self.start_time = time.perf_counter()
        self.last_time = self.start_time

        self.active = False

    def update(self, new_pos: Vector2d):
        if not self.active:
            print("Motion not active, ignoring update.")
            return
        
        self.last_pos = self.current_pos
        self.current_pos = new_pos

        self.time_update()
    
    def time_update(self):
        self.last_time = time.perf_counter()

    def delta_distance(self):
        return self.start_pos.distance_to(self.current_pos)

    def distance(self):
        return self.last_pos.distance_to(self.current_pos)

    def delta_velocity(self):
        elapsed_time = self.start_time_elapsed() / 1000 # Convert to seconds
        if elapsed_time == 0:
            return 0
        return self.distance() / elapsed_time
    
    def velocity(self):
        elapsed_time = self.time_elapsed() / 1000 # Convert to seconds
        if elapsed_time == 0:
            return 0
        return self.delta_distance() / elapsed_time

    def start_time_elapsed(self):
        return (time.perf_counter() - self.start_time) * 1000 # Convert to milliseconds
    
    def time_elapsed(self):
        return (time.perf_counter() - self.last_time) * 1000 # Convert to milliseconds

    def time_reset(self):
        self.start_time = time.perf_counter()
        self.last_time = self.start_time

    def reset(self, new_start_pos: Vector2d):
        self.start_pos = new_start_pos
        self.current_pos = new_start_pos
        self.start_time = time.perf_counter()
        self.last_time = self.start_time

class TimelessMotion:
    start_pos: Vector2d
    last_pos: Vector2d
    current_pos: Vector2d

    active: bool

    def __init__(self):
        self.start_pos = Vector2d(0, 0)
        self.last_pos = Vector2d(0, 0)
        self.current_pos = Vector2d(0, 0)

        self.active = False

    def update(self, new_pos: Vector2d):
        self.last_pos = self.current_pos
        self.current_pos = new_pos

    def delta_distance(self):
        return self.start_pos.distance_to(self.current_pos)

    def distance(self):
        return self.last_pos.distance_to(self.current_pos)

    def reset(self, new_start_pos: Vector2d = Vector2d(0, 0)):
        self.start_pos = new_start_pos
        self.current_pos = new_start_pos


class LocationlessMotion:
    start_time: float
    last_time: float

    active: bool

    def __init__(self):
        self.start_time = time.perf_counter()
        self.last_time = self.start_time

        self.active = False

    def update(self):
        self.last_time = time.perf_counter()

    def start_time_elapsed(self):
        return (time.perf_counter() - self.start_time) * 1000 # Convert to milliseconds
    
    def time_elapsed(self):
        return (time.perf_counter() - self.last_time) * 1000 # Convert to milliseconds

    def reset(self):
        self.start_time = time.perf_counter()
        self.last_time = self.start_time

    


    