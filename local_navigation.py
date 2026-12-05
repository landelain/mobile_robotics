"""Local obstacle avoidance for Thymio.

Call LocalNavigation.update() once per control tick with a fresh
prox.horizontal reading, the current (x_mm, y_mm, theta_rad) pose,
and the global path follower's requested (left, right) motor targets.
Send the returned targets to the motors.
"""

from collections.abc import Callable, Sequence
from enum import Enum, auto
from math import cos, sin
from time import monotonic

Pose = tuple[float, float, float]
MotorTargets = tuple[int, int]


class State(Enum):
    FOLLOW_PATH = auto()
    TURN_LEFT = auto()
    FOLLOW_BOUNDARY = auto()
    DRIVE_EXTRA = auto()
    RETURN_TO_PATH = auto()


FRONT_DETECT = 1600
FRONT_CLEAR = 1000
RIGHT_ACQUIRE = 500
RIGHT_LOST = 300
RIGHT_TARGET = 2000
BOUNDARY_LOSS_SECONDS = 0.25
TURN_SPEED = 80
BOUNDARY_SPEED = 80
EXTRA_SPEED = 80
EXTRA_DISTANCE_MM = 200.0


def follow_right_boundary(right_proximity: int) -> MotorTargets:
    """Steer left when too close and right when too far away."""
    correction = max(-30, min(30, round(0.03 * (right_proximity - RIGHT_TARGET))))
    return BOUNDARY_SPEED - correction, BOUNDARY_SPEED + correction


def return_to_path(pose_mm: Pose) -> None:
    """Placeholder called once at the end of the local maneuver."""


class LocalNavigation:
    def __init__(self, on_return_to_path: Callable[[Pose], None] = return_to_path):
        self.state = State.FOLLOW_PATH
        self._on_return_to_path = on_return_to_path
        self._right_missing_since: float | None = None
        self._extra_start: Pose | None = None

    def resume_path_following(self) -> None:
        """Call when the return-to-path controller has rejoined the path."""
        if self.state is State.RETURN_TO_PATH:
            self.state = State.FOLLOW_PATH

    def update(
        self,
        proximity: Sequence[int],
        pose_mm: Pose,
        path_targets: MotorTargets,
    ) -> MotorTargets:
        """Advance the state machine and return raw Thymio motor targets."""
        if self.state is State.RETURN_TO_PATH:
            return 0, 0

        # Front-left, center, front-right and far-right horizontal sensors.
        front = max(proximity[1:4])
        right = proximity[4]

        if self.state is State.FOLLOW_PATH and front < FRONT_DETECT:
            return path_targets

        if front >= FRONT_DETECT:
            self.state = State.TURN_LEFT
            self._right_missing_since = None
            self._extra_start = None
            return -TURN_SPEED, TURN_SPEED

        if self.state is State.TURN_LEFT:
            # Confirm the object is on the right before looking for its end.
            if front > FRONT_CLEAR or right < RIGHT_ACQUIRE:
                return -TURN_SPEED, TURN_SPEED
            self.state = State.FOLLOW_BOUNDARY

        if self.state is State.FOLLOW_BOUNDARY:
            if right >= RIGHT_LOST or front > FRONT_CLEAR:
                self._right_missing_since = None
                return follow_right_boundary(right)

            now = monotonic()
            if self._right_missing_since is None:
                self._right_missing_since = now
            if now - self._right_missing_since < BOUNDARY_LOSS_SECONDS:
                return BOUNDARY_SPEED, BOUNDARY_SPEED

            self._extra_start = tuple(pose_mm)
            self.state = State.DRIVE_EXTRA

        if self.state is State.DRIVE_EXTRA:
            x_start, y_start, heading = self._extra_start
            x, y, _ = pose_mm
            forward_mm = (x - x_start) * cos(heading) + (y - y_start) * sin(heading)
            if forward_mm < EXTRA_DISTANCE_MM:
                return EXTRA_SPEED, EXTRA_SPEED

            self.state = State.RETURN_TO_PATH
            self._on_return_to_path(tuple(pose_mm))
            return 0, 0

        return 0, 0
