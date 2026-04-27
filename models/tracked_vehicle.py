from dataclasses import dataclass, field

@dataclass
class TrackedVehicle:
    track_id: int
    bbox: tuple[int, int, int, int]   # x1, y1, x2, y2 (absolute pixels)
    class_name: str
    confidence: float
    is_emergency: bool = False
    centroid: tuple[int, int] = field(init=False)

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.bbox
        self.centroid = ((x1 + x2) // 2, (y1 + y2) // 2)
