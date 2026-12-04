
import math
from platform import node
import time
import asyncio


SPEED_TO_MM_S = 0.335
WHEEL_BASE = 95.0

FRONT_THRESHOLD = 1600
EMERGENCY_THRESHOLD = 4500
DT = 0.05


# ==================================================
# 1. FIND CLOSEST POINT ON GLOBAL PATH
# ==================================================

def closest_point_on_path(path, pose):

    if len(path) == 0:
        raise ValueError("Global path is empty")

    px, py = pose[0], pose[1]

    if len(path) == 1:
        return (
            path[0],
            math.hypot(
                px - path[0][0],
                py - path[0][1]
            ),
            0
        )

    best_point = None
    best_dist = float("inf")
    best_idx = 0

    for i in range(len(path) - 1):

        ax, ay = path[i]
        bx, by = path[i + 1]

        abx = bx - ax
        aby = by - ay

        seg_len_sq = abx**2 + aby**2

        if seg_len_sq == 0:
            t = 0.0
        else:
            t = (
                (px - ax) * abx
                + (py - ay) * aby
            ) / seg_len_sq

            t = max(0.0, min(1.0, t))

        cx = ax + t * abx
        cy = ay + t * aby

        d = math.hypot(px - cx, py - cy)

        if d < best_dist:
            best_point = (cx, cy)
            best_dist = d
            best_idx = i

    return best_point, best_dist, best_idx


# ==================================================
# 2. CALCULATE HEADING
# ==================================================

def wrap_angle(angle):

    return math.atan2(
        math.sin(angle),
        math.cos(angle)
    )


def compute_heading(a, b, prev_heading):

    dx = b[0] - a[0]
    dy = b[1] - a[1]

    distance = math.hypot(dx, dy)

    abs_heading = math.atan2(dy, dx)

    turn_angle = wrap_angle(
        abs_heading - prev_heading
    )

    return distance, turn_angle, abs_heading


# ==================================================
# 3. MONITORED MOTOR MOVEMENT
# ==================================================

async def monitored_move(
    left, right, duration,
    set_speed, node,
    turning=False
):

    start = time.monotonic()

    try:

        while time.monotonic() - start < duration:

            proximity = list(node.v.prox.horizontal)

            if len(proximity) < 7:
                print("Invalid sensor readings")
                return False

            if max(proximity) >= EMERGENCY_THRESHOLD:
                print("Emergency stop")
                return False

            if turning:
                blocked = max(proximity) > 2500
            else:
                blocked = max(proximity[:5]) > FRONT_THRESHOLD

            if blocked:
                print("Obstacle detected during return")
                return False

            await set_speed(left, right)

            remaining = duration - (
                time.monotonic() - start
            )

            if remaining > 0:
                await asyncio.sleep(min(DT, remaining))

        return True

    finally:

        await set_speed(0, 0)


# ==================================================
# 4. ROTATE ROBOT
# ==================================================

async def turn(v, theta, set_speed, node):

    if v <= 0:
        raise ValueError("Speed must be positive")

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
        turning=True
    )


# ==================================================
# 5. DRIVE FORWARD
# ==================================================

async def forward(v, d, set_speed, node):

    if v <= 0:
        raise ValueError("Speed must be positive")

    duration = d / v

    thymio_v = v / SPEED_TO_MM_S

    return await monitored_move(
        thymio_v,
        thymio_v,
        duration,
        set_speed,
        node
    )


# ==================================================
# 6. RETURN TO GLOBAL PATH
# ==================================================

async def return_to_path(
    global_path,
    robot_pose,
    set_speed,
    node,
    v=30
):

    point, dist, seg = closest_point_on_path(
        global_path,
        robot_pose
    )

    print("rec global path", global_path)
    print("sel seg", seg)
    print("ret p", point)
    print("R pose", robot_pose)
    
    distance, heading, abs_heading = compute_heading(
        robot_pose,
        point,
        robot_pose[2]
    )

    print("RETURN_TO_PATH")
    print("Current pose:", robot_pose)
    print("Return point:", point)
    print("Distance:", round(distance, 2), "mm")
    print("Rotation:", round(math.degrees(heading), 2))

    if distance <= 5:
        print("Estimated pose already on path")
        return True

    # Rotate towards the return point
    success = await turn(
        v, heading,
        set_speed, node
    )

    if not success:
        return False

    # Drive towards the return point
    success = await forward(
        v, distance,
        set_speed, node
    )

    if not success:
        return False

    # Align with the direction of the global path
    a = global_path[seg]
    b = global_path[seg + 1]

    path_heading = math.atan2(
        b[1] - a[1],
        b[0] - a[0]
    )

    alignment_angle = wrap_angle(
        path_heading - abs_heading
    )

    success = await turn(
        v, alignment_angle,
        set_speed, node
    )

    if not success:
        return False

    print("Return manoeuvre completed")

    return True
