
import math
import time
from enum import Enum, auto


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_SPEED = 200
TURN_SPEED = 200
CLEAR_SPEED = 150
SEARCH_SPEED = 150

FRONT_THRESHOLD = 2500
FRONT_BLOCKED = 1200
EMERGENCY_THRESHOLD = 5000

SIDE_TARGET = 2000
SIDE_LOST = 300
SIDE_DETECTED = 500

KP = 0.03
MAX_CORRECTION = 50

TURN_TOLERANCE = math.radians(5)

CLEARANCE_DISTANCE = 150.0  # mm
LOST_CONFIRM_TIME = 1.0    # seconds

MAX_AVOIDANCE_TIME = 60.0   # seconds
MAX_MOTOR_SPEED = 150


# ==================================================
# 2. NAVIGATION STATES
# ==================================================

class State(Enum):
    FOLLOW_PATH = auto()
    TURN_LEFT = auto()
    FOLLOW_BOUNDARY = auto()
    CLEAR_OBSTACLE = auto()
    RETURN_TO_PATH = auto()
    STOPPED = auto()


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def wrap_angle(angle):
    return math.atan2(
        math.sin(angle),
        math.cos(angle)
    )


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def distance_between(a, b):
    return math.hypot(
        b[0] - a[0],
        b[1] - a[1]
    )


# ==================================================
# 4. LOCAL NAVIGATION CONTROLLER
# ==================================================

class LocalNavigation:

    def __init__(self):

        self.state = State.FOLLOW_PATH

        self.target_heading = None
        self.clearance_start = None

        self.boundary_seen = False
        self.lost_since = None
        self.avoidance_start = None

    @property
    def return_requested(self):
        return self.state == State.RETURN_TO_PATH

    def reset(self):

        self.state = State.FOLLOW_PATH

        self.target_heading = None
        self.clearance_start = None

        self.boundary_seen = False
        self.lost_since = None
        self.avoidance_start = None

    def start_left_turn(self, robot_pose):

        self.target_heading = wrap_angle(
            robot_pose[2] + math.pi / 2
        )

        self.lost_since = None
        self.state = State.TURN_LEFT

    def update(
        self,
        proximity,
        robot_pose,
        normal_command=(0, 0),
        can_return=False
    ):

        # robot_pose = (x_mm, y_mm, theta_rad)
        # proximity = Thymio horizontal sensor values
        # normal_command = global navigation motor command

        now = time.monotonic()

        if len(proximity) < 5:
            self.state = State.STOPPED
            return 0, 0

        front = max(proximity[1:4])
        right = proximity[4]

        # ------------------------------------------
        # SAFETY CHECK
        # ------------------------------------------

        if max(proximity[:5]) >= EMERGENCY_THRESHOLD:

            self.state = State.STOPPED
            return 0, 0

        if self.state == State.STOPPED:
            return 0, 0

        if self.state == State.RETURN_TO_PATH:
            return 0, 0

        if self.avoidance_start is not None:

            if now - self.avoidance_start > MAX_AVOIDANCE_TIME:

                self.state = State.STOPPED
                return 0, 0

        # ------------------------------------------
        # STATE 1: FOLLOW GLOBAL PATH
        # ------------------------------------------

        if self.state == State.FOLLOW_PATH:

            if max(proximity[:5]) > FRONT_THRESHOLD:

                self.avoidance_start = now
                self.boundary_seen = False

                self.start_left_turn(robot_pose)

                return 0, 0

            return normal_command

        # ------------------------------------------
        # STATE 2: TURN 90 DEGREES LEFT
        # ------------------------------------------

        if self.state == State.TURN_LEFT:

            heading_error = wrap_angle(
                self.target_heading - robot_pose[2]
            )

            if abs(heading_error) <= TURN_TOLERANCE:

                self.state = State.FOLLOW_BOUNDARY
                return 0, 0

            direction = 1 if heading_error > 0 else -1

            speed = clamp(
                60 * abs(heading_error),
                35,
                TURN_SPEED
            )

            return (
                int(-direction * speed),
                int(direction * speed)
            )

        # ------------------------------------------
        # STATE 3: FOLLOW OBSTACLE BOUNDARY
        # ------------------------------------------

        if self.state == State.FOLLOW_BOUNDARY:

            # Another obstacle or a corner in front
            if front > FRONT_BLOCKED:
                return 30, 80

            # Remember that the obstacle has actually
            # been detected on the right-hand side.
            if right > SIDE_DETECTED:

                self.boundary_seen = True

            # Search for the boundary if it has
            # not yet been detected.
            if not self.boundary_seen:

                return SEARCH_SPEED, 30

            # Check whether the boundary disappears.
            if right < SIDE_LOST:

                if self.lost_since is None:

                    self.lost_since = now

                if now - self.lost_since >= LOST_CONFIRM_TIME:

                    self.clearance_start = (
                        robot_pose[0],
                        robot_pose[1]
                    )

                    self.state = State.CLEAR_OBSTACLE

                    return CLEAR_SPEED, CLEAR_SPEED

                return CLEAR_SPEED, 30

            self.lost_since = None

            # Proportional boundary following
            error = right - SIDE_TARGET

            correction = clamp(
                KP * error,
                -MAX_CORRECTION,
                MAX_CORRECTION
            )

            left_speed = BASE_SPEED - correction
            right_speed = BASE_SPEED + correction

            return (
                int(clamp(left_speed, 0, MAX_MOTOR_SPEED)),
                int(clamp(right_speed, 0, MAX_MOTOR_SPEED))
            )

        # ------------------------------------------
        # STATE 4: CLEAR THE OBSTACLE
        # ------------------------------------------

        if self.state == State.CLEAR_OBSTACLE:

            if front > FRONT_BLOCKED:

                self.start_left_turn(robot_pose)

                return 0, 0

            # If the obstacle reappears, continue
            # following its boundary.
            if right > SIDE_DETECTED:

                self.lost_since = None
                self.state = State.FOLLOW_BOUNDARY

                return 0, 0

            travelled = distance_between(
                self.clearance_start,
                robot_pose
            )

            if travelled < CLEARANCE_DISTANCE:

                return CLEAR_SPEED, CLEAR_SPEED

            # The obstacle has been cleared locally.
            # The intended return route must also
            # be confirmed safe before handover.
            if can_return:

                self.state = State.RETURN_TO_PATH

                return 0, 0

            # Return route is not yet clear:
            # curve right to search for the boundary.
            return SEARCH_SPEED, 30

        return 0, 0
