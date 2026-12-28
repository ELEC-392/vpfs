from typing import Final
from enum import Enum

class OperatingMode(str, Enum):
    LAB = "Lab"
    SIMULATION = "Simulation"
    COMPETITION = "Competition"

MODE = OperatingMode.COMPETITION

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

# Teleoperation and manual rescues
TELEOP_FINE:       Final[float] = 10.0   # cash per declared teleop takeover
TELEOP_REPUTATION: Final[float] = 5.0    # reputation per declared teleop takeover
RESCUE_FINE:       Final[float] = 30.0   # runner on the map, or undeclared teleop
RESCUE_REPUTATION: Final[float] = 25.0   # the held fare is also forfeited

# Emergency fares
EMERGENCY_DROP_REPUTATION: Final[float] = 10.0   # lost when a passenger is dropped for an emergency
EMERGENCY_FARES_PER_RUN: Final[int] = 6          # change this to release more or fewer
EMERGENCY_WINDOW = (0.1, 0.8)                    # first and last release, as fractions of the run
# Release times, evenly spaced across the window
EMERGENCY_RELEASE_AT = tuple(
    EMERGENCY_WINDOW[0] + i * (EMERGENCY_WINDOW[1] - EMERGENCY_WINDOW[0]) / max(1, EMERGENCY_FARES_PER_RUN - 1)
    for i in range(EMERGENCY_FARES_PER_RUN))
EMERGENCY_LIFETIME: Final[int] = 180             # seconds it can be claimed
HOSPITAL = (93.0, 299.0)                         # spawn point P25; confirm on the mats

# Competition score
ALPHA_MIN, ALPHA_MAX, ALPHA_DEFAULT = 0.3, 0.7, 0.5
MIN_FARES_TO_RANK = 2

ACHIEVEMENT_BONUS:  Final[float] = 0.20   # fraction of base fare karma added per achievement