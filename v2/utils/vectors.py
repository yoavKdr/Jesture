from dataclasses import dataclass
import math

@dataclass
class Vector2d:
    x: float = 0.0
    y: float = 0.0

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def distance_to(self, other: "Vector2d") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)
    
    def lerp(self, target: "Vector2d", t: float) -> "Vector2d":
        return Vector2d(
            self.x + (target.x - self.x) * t,
            self.y + (target.y - self.y) * t
        )


    def __add__(self, other: "Vector2d") -> "Vector2d":
        return Vector2d(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vector2d") -> "Vector2d":
        return Vector2d(self.x - other.x, self.y - other.y)

    def __mul__(self, scalar: float) -> "Vector2d":
        return Vector2d(self.x * scalar, self.y * scalar)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector2d):
            return NotImplemented
        return math.isclose(self.x, other.x) and math.isclose(self.y, other.y)
    
    def __repr__(self) -> str:
        return f"Vector2d(x={self.x:.2f}, y={self.y:.2f})"