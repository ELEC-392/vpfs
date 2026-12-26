from typing import Final
from enum import Enum

class OperatingMode(str, Enum):
    LAB = "Lab"
    HOME = "Home"
    MATCH = "Match"

MODE = OperatingMode.MATCH

POSITION_TOLERANCE = 20
PICKUP_DURATION = 5

BASE_FARE: Final[float] = 10.0
DIST_FARE_NORMAL: Final[float] = 10.0
DIST_FARE_SUBSIDIZED: Final[float] = 5.0

REPUTATION_NORMAL: Final[int] = 5
REPUTATION_SUBSIDIZED: Final[int] = 10

# Referee judging constants (Winter 2027 rules)
VIOLATION_STANDARD: Final[float] = 2.0    # reputation lost per standard violation (no cash)
VIOLATION_SEVERE:   Final[float] = 20.0   # reputation lost per severe violation, collisions included
COLLISION_FINE:     Final[float] = 20.0   # cash lost per collision
IDLE_FINE:          Final[float] = 5.0    # cash lost per 60 s of idling
IDLE_REPUTATION:    Final[float] = 2.0    # reputation lost per 60 s of idling

# Emergency fares
EMERGENCY_DROP_REPUTATION: Final[float] = 10.0   # lost when a passenger is dropped for an emergency
EMERGENCY_RELEASE_AT = (0.2, 0.45, 0.7)          # fraction of the run at which each one appears
EMERGENCY_LIFETIME: Final[int] = 180             # seconds it can be claimed
HOSPITAL = (93.0, 299.0)                         # spawn point P25; confirm on the mats

# Competition score
ALPHA_MIN, ALPHA_MAX, ALPHA_DEFAULT = 0.3, 0.7, 0.5
MIN_FARES_TO_RANK = 2

ACHIEVEMENT_BONUS:  Final[float] = 0.20   # fraction of base fare karma added per achievement