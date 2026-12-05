import math
import time
from enum import Enum, auto


# ==================================================
# 1. CONFIGURATION
# ==================================================

BASE_SPEED = 100          # must leave room for +/- MAX_CORRECTION under the cap
TURN_SPEED = 150
CLEAR_SPEED = 120
SEARCH_SPEED = 120
MAX_MOTOR_SPEED = 150

FRONT_THRESHOLD = 1500    # start avoidance (earlier than before)
FRONT_BLOCKED = 1800      # obstacle/corner ahead while following a boundary
EMERGENCY_THRESHOLD = 4000

SIDE_TARGET = 1500
SIDE_LOST = 300
SIDE_DETECTED = 500

KP = 0.03
MAX_CORRECTION = 50

TURN_TOLERANCE = math.radians(5)

CLEARANCE_DISTANCE = 250.0   # mm driven after the boundary is lost
LOST_CONFIRM_TIME = 1.0      # seconds

# Time fallbacks: if the pose estimate stalls (or is wrong) the distance
# conditions would never be met and the robot would drive straight forever.
CLEAR_MAX_TIME = 10.0        # s  (250 mm at CLEAR_SPEED takes about 6 s)

MAX_AVOIDANCE_TIME = 60.0    # seconds


# ==================================================
# 2. NAVIGATION STATES
# ==================================================

class State(Enum):
    FOLLOW_PATH = auto()
    TURN_LEFT = auto()
    FOLLOW_BOUNDARY = auto()
    CLEAR_OBSTACLE = auto()
    RETURN_TO_GLOBAL_PATH = auto()
    STOPPED = auto()


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, minimum, maximum):
    return max(minimum, min(maximum, value))


def distance_between(a, b):
    return math.hypot(b[0] - a[0], b[1] - a[1])


# ==================================================
# 4. LOCAL NAVIGATION CONTROLLER
# ==================================================

class LocalNavigation:

    def __init__(self, debug=False):
        self.debug = debug
        self.reset()

    # ----------------------------------------------
    @property
    def return_requested(self):
        return self.state == State.RETURN_TO_GLOBAL_PATH

    def reset(self):
        self.state = State.FOLLOW_PATH

        self.target_heading = None

        self.clearance_start = None

        self.boundary_seen = False
        self.lost_since = None
        self.avoidance_start = None

        self.state_since = None        # time the current state was entered
        self._seen_state = None
        self._last_log = 0.0

    def _log(self, text):
        if self.debug:
            print("[nav]", text)

    def return_finished(self, success):
        """Resume path following after a successful merge."""
        if success:
            self.reset()
        else:
            self.state = State.STOPPED

    # ----------------------------------------------
    def start_left_turn(self, robot_pose):
        self.target_heading = wrap_angle(robot_pose[2] + math.pi / 2)
        self.boundary_seen = False      # search for the new boundary
        self.lost_since = None
        self.state = State.TURN_LEFT

    @staticmethod
    def _rotate_towards(target, current):
        err = wrap_angle(target - current)
        if abs(err) <= TURN_TOLERANCE:
            return True, (0, 0)
        direction = 1 if err > 0 else -1
        speed = clamp(60 * abs(err), 35, TURN_SPEED)
        return False, (int(-direction * speed), int(direction * speed))

    # ----------------------------------------------
    def update(
        self,
        proximity,
        robot_pose,
        normal_command=(0, 0),
        can_return=False,
        path_heading=None
    ):
        # robot_pose    = (x_mm, y_mm, theta_rad)
        # proximity     = Thymio horizontal sensor values
        # normal_command = global navigation motor command
        # path_heading is accepted for compatibility with existing callers.

        now = time.monotonic()

        # Remember when the current state was entered
        if self.state != self._seen_state:
            self._seen_state = self.state
            self.state_since = now
            self._log(
                "-> %s  pose=(%.0f, %.0f, %.0f deg)  prox=%s" % (
                    self.state.name, robot_pose[0], robot_pose[1],
                    math.degrees(robot_pose[2]), list(proximity)[:5]
                )
            )

        if len(proximity) < 5:
            self.state = State.STOPPED
            return 0, 0

        # Sensors 1-2 only: sensor 3 looks at the wall being followed
        front = max(proximity[1:3])
        right = proximity[4]

        # ------------------------------------------
        # SAFETY CHECK
        # ------------------------------------------

        if max(proximity[:5]) >= EMERGENCY_THRESHOLD:
            self.state = State.STOPPED
            return 0, 0

        if self.state == State.STOPPED:
            return 0, 0

        if self.state == State.RETURN_TO_GLOBAL_PATH:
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
                self.start_left_turn(robot_pose)
                return 0, 0

            return normal_command

        # ------------------------------------------
        # STATE 2: TURN 90 DEGREES LEFT
        # ------------------------------------------

        if self.state == State.TURN_LEFT:

            done, cmd = self._rotate_towards(
                self.target_heading, robot_pose[2]
            )
            if done:
                self.state = State.FOLLOW_BOUNDARY
            return cmd

        # ------------------------------------------
        # STATE 3: FOLLOW OBSTACLE BOUNDARY
        # ------------------------------------------

        if self.state == State.FOLLOW_BOUNDARY:

            # Another obstacle or a corner in front
            if front > FRONT_BLOCKED:
                return 30, 80

            if right > SIDE_DETECTED:
                self.boundary_seen = True

            # Search for the boundary (curve right)
            if not self.boundary_seen:
                return SEARCH_SPEED, 30

            # Boundary disappeared?
            if right < SIDE_LOST:

                if self.lost_since is None:
                    self.lost_since = now

                if now - self.lost_since >= LOST_CONFIRM_TIME:
                    self.clearance_start = (robot_pose[0], robot_pose[1])
                    self.state = State.CLEAR_OBSTACLE
                    return CLEAR_SPEED, CLEAR_SPEED

                return CLEAR_SPEED, 30

            self.lost_since = None

            # Proportional boundary following
            error = right - SIDE_TARGET
            correction = clamp(KP * error, -MAX_CORRECTION, MAX_CORRECTION)

            left_speed = BASE_SPEED - correction
            right_speed = BASE_SPEED + correction

            return (
                int(clamp(left_speed, 0, MAX_MOTOR_SPEED)),
                int(clamp(right_speed, 0, MAX_MOTOR_SPEED))
            )

        # ------------------------------------------
        # STATE 4: CLEAR THE OBSTACLE SIDEWAYS
        # ------------------------------------------

        if self.state == State.CLEAR_OBSTACLE:

            if front > FRONT_BLOCKED:
                self.start_left_turn(robot_pose)
                return 0, 0

            # Obstacle reappeared: keep following it
            if right > SIDE_DETECTED:
                self.lost_since = None
                self.state = State.FOLLOW_BOUNDARY
                return 0, 0

            travelled = distance_between(self.clearance_start, robot_pose)
            elapsed = now - self.state_since

            if self.debug and now - self._last_log >= 1.0:
                self._last_log = now
                self._log(
                    "CLEAR travelled=%.0f/%.0f mm  t=%.1f/%.1f s  right=%d" % (
                        travelled, CLEARANCE_DISTANCE,
                        elapsed, CLEAR_MAX_TIME, right
                    )
                )

            if travelled < CLEARANCE_DISTANCE and elapsed < CLEAR_MAX_TIME:
                return CLEAR_SPEED, CLEAR_SPEED

            if travelled < CLEARANCE_DISTANCE:
                self._log("CLEAR time fallback: pose did not advance enough")

            if can_return:
                self.state = State.RETURN_TO_GLOBAL_PATH
            return 0, 0

        return 0, 0
