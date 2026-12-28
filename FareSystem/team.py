import time

from utils import Point

class Team:
    def __init__(self, number: int, check_fails: int = 0):
        self.number = number
        self.check_fails = check_fails
        self.money = 0
        self.karma = max(-100, min(100, 30 - check_fails * 2))
        self.currentFare : int or None = None
        self.pos = Point(0, 0)
        self.heading = 0.0  # radians, w.r.t. world X axis
        self.lastPosUpdate = 0
        self.lastStatus = 0

        # Match-level violation totals (used by referee panel; persist across fares)
        self.collisions: int = 0
        self.idles: int = 0
        self.standard_violations: int = 0
        self.severe_violations:   int = 0
        self.rescues:  int = 0
        self.teleops:  int = 0
        self.teleop:  bool = False  # True between a declared teleop start and stop

    def fresh(self) -> "Team":
        """A copy with starting scores; keeps identity and last known position."""
        new = Team(self.number, self.check_fails)
        for attr in ("name", "pos", "heading", "lastPosUpdate", "lastStatus"):
            if hasattr(self, attr):
                setattr(new, attr, getattr(self, attr))
        return new

    def update_position(self, pos: Point, heading: float = 0.0):
        self.pos = pos
        self.heading = heading
        self.lastPosUpdate = time.time()
