import math
import time
import asyncio


SPEED_TO_MM_S = 0.335
WHEEL_BASE = 95.0

FRONT_THRESHOLD = 1500      # forward motion
TURN_THRESHOLD = 2000       # sensors on the side we rotate toward
EMERGENCY_THRESHOLD = 4000
DT = 0.05

MERGE_LOOKAHEAD = 250.0     # mm ahead of the closest point
MIN_TURN = math.radians(2)  # ignore smaller turns
POSE_SETTLE_TIME = 0.2      # let the Kalman filter settle after a move


# ==================================================
# 1. PATH HELPERS
# ==================================================

def closest_point_on_path(path, pose, start_idx=0):
    """Closest point on the polyline, searching from segment start_idx.

    Returns (point, distance, segment_index).
    """

    if len(path) == 0:
        raise ValueError("Global path is empty")

    px, py = pose[0], pose[1]

    if len(path) == 1:
        return path[0], math.hypot(px - path[0][0], py - path[0][1]), 0

    start_idx = max(0, min(start_idx, len(path) - 2))

    best_point = None
    best_dist = float("inf")
    best_idx = start_idx

    for i in range(start_idx, len(path) - 1):

        ax, ay = path[i]
        bx, by = path[i + 1]

        abx = bx - ax
        aby = by - ay
        seg_len_sq = abx ** 2 + aby ** 2

        if seg_len_sq == 0:
            t = 0.0
        else:
            t = ((px - ax) * abx + (py - ay) * aby) / seg_len_sq
            t = max(0.0, min(1.0, t))

        cx = ax + t * abx
        cy = ay + t * aby
        d = math.hypot(px - cx, py - cy)

        if d < best_dist:
            best_point = (cx, cy)
            best_dist = d
            best_idx = i

    return best_point, best_dist, best_idx


def point_ahead(path, seg, point, lookahead):
    """Move `lookahead` mm forward along the path from `point` on `seg`."""

    remaining = lookahead
    cur = point

    for i in range(seg, len(path) - 1):
        nxt = path[i + 1]
        d = math.hypot(nxt[0] - cur[0], nxt[1] - cur[1])

        if d > 0 and d >= remaining:
            t = remaining / d
            return (
                (cur[0] + t * (nxt[0] - cur[0]),
                 cur[1] + t * (nxt[1] - cur[1])),
                i
            )

        remaining -= d
        cur = nxt

    return path[-1], max(len(path) - 2, 0)


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def compute_heading(pose, target):
    """Distance to target, and the turn needed from the current heading."""

    dx = target[0] - pose[0]
    dy = target[1] - pose[1]

    distance = math.hypot(dx, dy)
    abs_heading = math.atan2(dy, dx)
    turn_angle = wrap_angle(abs_heading - pose[2])

    return distance, turn_angle, abs_heading


# ==================================================
# 2. MONITORED MOTOR MOVEMENT
# ==================================================

def is_blocked(proximity, turning, direction):
    """Check only the sensors that can actually hit something.

    direction > 0: counter-clockwise turn (front-left and rear-right swing out)
    direction < 0: clockwise turn (front-right and rear-left swing out)
    """

    if turning:
        if direction > 0:
            relevant = (proximity[0], proximity[1], proximity[6])
        else:
            relevant = (proximity[3], proximity[4], proximity[5])
        return max(relevant) > TURN_THRESHOLD

    return max(proximity[1:4]) > FRONT_THRESHOLD


async def monitored_move(
    left, right, duration,
    set_speed, node,
    turning=False, direction=0
):

    start = time.monotonic()

    try:

        while time.monotonic() - start < duration:

            proximity = list(node.v.prox.horizontal)

            if len(proximity) < 7:
                print("Invalid sensor readings")
                return False

            emergency_sensors = proximity if turning else proximity[:5]
            if max(emergency_sensors) >= EMERGENCY_THRESHOLD:
                print("Emergency stop")
                return False

            if is_blocked(proximity, turning, direction):
                phase = "turning" if turning else "driving toward path"
                print(f"Return blocked while {phase}: prox={proximity}")
                return False

            await set_speed(left, right)

            remaining = duration - (time.monotonic() - start)
            if remaining > 0:
                await asyncio.sleep(min(DT, remaining))

        return True

    finally:
        await set_speed(0, 0)


# ==================================================
# 3. ROTATE AND DRIVE
# ==================================================

async def turn(v, theta, set_speed, node):

    if v <= 0:
        raise ValueError("Speed must be positive")

    if abs(theta) < MIN_TURN:
        return True

    arc = abs(theta) * WHEEL_BASE / 2
    duration = arc / v
    thymio_v = v / SPEED_TO_MM_S
    direction = 1 if theta > 0 else -1

    return await monitored_move(
        -direction * thymio_v,
        direction * thymio_v,
        duration,
        set_speed,
        node,
        turning=True,
        direction=direction
    )


async def forward(v, d, set_speed, node):

    if v <= 0:
        raise ValueError("Speed must be positive")

    if d <= 0:
        return True

    duration = d / v
    thymio_v = v / SPEED_TO_MM_S

    return await monitored_move(
        thymio_v, thymio_v, duration,
        set_speed, node
    )


# ==================================================
# 4. RETURN TO GLOBAL PATH
# ==================================================

async def return_to_path(global_path, get_pose, set_speed, node, v=30, start_idx=0):
    """Steer to a point ahead on the path using live pose feedback."""
    if v <= 0:
        raise ValueError("Speed must be positive")

    pose = get_pose()
    point, _, seg = closest_point_on_path(global_path, pose, start_idx)
    target, seg = point_ahead(global_path, seg, point, MERGE_LOOKAHEAD)
    print(f"RETURN_TO_PATH: pose={pose}, target={target}")

    tolerance = math.radians(6)
    distance_tolerance = 20.0
    drive_speed = min(120, v / SPEED_TO_MM_S)
    deadline = time.monotonic() + max(20.0, math.dist(pose[:2], target) / v + 20.0)
    path_heading = None
    if len(global_path) >= 2:
        a, b = global_path[seg:seg + 2]
        if a[0] != b[0] or a[1] != b[1]:
            path_heading = math.atan2(b[1] - a[1], b[0] - a[0])

    try:
        while time.monotonic() < deadline:
            pose = get_pose()
            if not all(math.isfinite(value) for value in pose):
                print("Return stopped: invalid pose")
                return False

            distance, error, _ = compute_heading(pose, target)
            at_target = distance <= distance_tolerance
            if at_target:
                if path_heading is None:
                    return True
                error = wrap_angle(path_heading - pose[2])
                if abs(error) <= tolerance:
                    print("Return complete: on path and aligned")
                    return True

            turning = at_target or abs(error) > math.radians(15)
            direction = 1 if error > 0 else -1
            proximity = list(node.v.prox.horizontal)
            if len(proximity) < 7 or max(proximity) >= EMERGENCY_THRESHOLD:
                print(f"Return stopped: invalid or emergency readings {proximity}")
                return False
            if is_blocked(proximity, turning, direction):
                phase = "aligning on path" if at_target else (
                    "turning toward merge point" if turning else "driving to merge point"
                )
                print(f"Return blocked while {phase}: {proximity}")
                return False

            if turning:
                speed = min(75, max(35, 65 * abs(error)))
                await set_speed(-direction * speed, direction * speed)
            else:
                speed = min(drive_speed, max(25, distance))
                correction = 80 * error
                await set_speed(speed - correction, speed + correction)
            await asyncio.sleep(DT)

        print("Return timed out before reaching and aligning with the path")
        return False
    finally:
        await set_speed(0, 0)
