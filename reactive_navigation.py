"""Follow a global waypoint route with reactive IR obstacle avoidance."""

import asyncio
import math
import time

# Real-world mm per planner/EKF map unit. 1.0 if the map really is in mm.
# Measure it with calibrate_straight_drive() below.
MM_PER_MAP_UNIT = 1.0
ARRIVAL_TOLERANCE = 20.0  # real mm
PASS_DISTANCE = 70.0      # real mm to drive straight on after the IR clears, before rejoining
PASS_SPEED = 100          # wheel speed while driving on
HEADING_PROBE_DISTANCE = 20.0  # real mm ahead of the robot used to pick the rejoin point

EMERGENCY_IR = 4000       # front IR reading that triggers the recovery
BACKUP_SPEED = -100       # wheel speed while reversing
BACKUP_TIME = 0.6         # s to reverse
TURN_SPEED = 80           # wheel speed while turning away (left/right opposite)
TURN_TIME = 0.5           # s to turn away; raise for a bigger turn
MAX_RECOVERIES = 5        # recoveries allowed before giving up


def map_dist(a, b):
    """Distance between two map points, in real mm."""
    return math.dist(a, b) * MM_PER_MAP_UNIT


def angle_to_waypoint(pose, waypoint):
    x, y, heading = pose
    error = math.atan2(waypoint[1] - y, waypoint[0] - x) - heading
    return math.atan2(math.sin(error), math.cos(error))


def closest_point_on_path(path, pose, start_segment=0,
                          probe_distance=HEADING_PROBE_DISTANCE):
    """
    Find the best point on a polyline path to rejoin, measured from a probe
    point that lies `probe_distance` real mm ahead of the robot along its heading.

    path: list of (x, y) waypoints
    pose: (x, y, theta) with theta in rad. With only (x, y) there is no
        heading, so the robot's own position is used as the probe.
    start_segment: first segment to consider. Segments before it are ignored,
        so the robot can never be sent backwards along the route.
    probe_distance: how far ahead of the robot the probe point sits (real mm).

    Returns: (closest_point, distance_from_probe, segment_index)
    """
    px, py = pose[0], pose[1]
    if len(pose) >= 3:
        ahead = probe_distance / MM_PER_MAP_UNIT  # real mm -> map units
        px += ahead * math.cos(pose[2])
        py += ahead * math.sin(pose[2])

    if len(path) == 1:
        return path[0], math.hypot(px - path[0][0], py - path[0][1]), 0

    start_segment = max(0, min(start_segment, len(path) - 2))
    best_point, best_dist, best_idx = None, float("inf"), start_segment

    for i in range(start_segment, len(path) - 1):
        ax, ay = path[i]
        bx, by = path[i + 1]
        abx, aby = bx - ax, by - ay
        seg_len_sq = abx**2 + aby**2

        if seg_len_sq == 0:          # degenerate segment (duplicate point)
            t = 0.0
        else:
            # Projection parameter of the pose onto the segment, clamped to [0, 1]
            t = ((px - ax) * abx + (py - ay) * aby) / seg_len_sq
            t = max(0.0, min(1.0, t))

        cx, cy = ax + t * abx, ay + t * aby
        d = math.hypot(px - cx, py - cy)

        if d < best_dist:
            best_point, best_dist, best_idx = (cx, cy), d, i

    return best_point, best_dist, best_idx


def plan_return(path, pose, waypoint_index, tolerance=ARRIVAL_TOLERANCE):
    """
    After an avoidance manoeuvre, pick where to rejoin the global path.

    Returns (return_point, next_waypoint_index). return_point is None when
    the closest point is (almost) a waypoint, so the robot can just head to
    that waypoint directly.
    """
    point, _, segment = closest_point_on_path(
        path, pose, start_segment=max(waypoint_index - 1, 0)
    )
    next_index = min(segment + 1, len(path) - 1)
    if map_dist(point, path[next_index]) <= tolerance:
        return None, next_index
    return point, next_index


class ReactiveSteering:
    """Use front IR measurements and the active waypoint to steer."""

    def __init__(self):
        self.active = False
        self.clear_time = 0.0
        self.turn_side = 0

    def update_mode(self, front_ir, dt):
        strongest = max(front_ir)
        if strongest > 1600:
            self.active = True
            self.clear_time = 0.0
        elif self.active:
            self.clear_time = self.clear_time + dt if strongest < 1000 else 0.0
            if self.clear_time >= 1.0:
                self.active = False
                self.clear_time = 0.0
                self.turn_side = 0
        return self.active

    def wheel_targets(self, front_ir, heading_error):
        far_left, near_left, center, near_right, far_right = front_ir

        if center < 200:
            self.turn_side = 0
        elif center > 600 and self.turn_side == 0:
            imbalance = near_right + far_right - near_left - far_left
            preference = imbalance or heading_error
            self.turn_side = 1 if preference >= 0 else -1

        cruise = max(60.0, 160.0 - 0.03 * center)
        turn = (
            0.05 * (near_right - near_left)
            + 0.04 * (far_right - far_left)
            + 0.06 * center * self.turn_side
            + 20.0 * heading_error
        )
        return tuple(int(max(-200, min(200, speed)))
                     for speed in (cruise - turn, cruise + turn))


def waypoint_wheels(error):
    """Normal waypoint steering from the existing navigation controller."""
    if abs(error) > math.radians(15):
        direction = 1 if error > 0 else -1
        return -60 * direction, 60 * direction

    correction = 50 * error
    return int(100 - correction), int(100 + correction)


async def calibrate_straight_drive(set_speed, read_pose, speed=PASS_SPEED, duration=3.0):
    """Drive straight and report how far the pose says the robot went.

    Measure the real distance with a ruler (same reference point on the robot
    before and after), then:
        MM_PER_MAP_UNIT = real_mm / reported_map_distance
    The real distance / duration also gives the robot's true speed in mm/s.
    """
    start = tuple(read_pose()[:2])
    await set_speed(speed, speed)
    await asyncio.sleep(duration)
    await set_speed(0, 0)
    await asyncio.sleep(1.0)  # let the robot stop and the pose catch up
    end = tuple(read_pose()[:2])
    travelled = math.dist(start, end)
    # print(f"Pose says {travelled:.1f} map units over {duration:.1f} s at speed {speed}. "
    #       f"Measure the real distance: MM_PER_MAP_UNIT = real_mm / {travelled:.1f}")
    return travelled


async def follow_reactive_path(
    global_path, set_speed, node, timeout=120.0, *, read_pose=None, go_to=None
):
    """Follow planner coordinates in mm using the EKF pose (heading in rad)."""
    import kalman_filter as kf

    if len(global_path) == 0:
        raise ValueError("Global planner returned an empty path")

    steering = ReactiveSteering()
    waypoint_index = 1 if len(global_path) > 1 else 0
    last_index = len(global_path) - 1
    return_point = None  # temporary target on the global path after avoiding
    pass_start = None    # (x, y) where the IR cleared; set while driving on past the obstacle
    recoveries = 0       # emergency back-ups since avoidance last completed
    filter_task = None

    waypoint_task = None

    async def stop_waypoint():
        nonlocal waypoint_task
        if waypoint_task is not None:
            task = waypoint_task
            waypoint_task = None
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    await set_speed(0, 0)

    try:
        await node.wait_for_variables({"prox.horizontal"})

        if read_pose is None:
            try:
                filter_task, pose_filter = await asyncio.wait_for(
                    kf.start_kalman(node), timeout=10.0
                )
            except asyncio.TimeoutError:
                kf.cam_running = False
                # print("No initial pose from Vision")
                return False

            def read_pose():
                return pose_filter.x

        if len(global_path) == 1:
            # Only the target was given, so there is no line to rejoin. Build
            # the leg from where the robot starts to that target.
            global_path = [tuple(read_pose()[:2]), global_path[0]]
            waypoint_index = last_index = 1

        deadline = previous = time.monotonic()
        deadline += timeout
        while time.monotonic() < deadline:
            if filter_task is not None and filter_task.done():
                filter_task.result()
                # print("Kalman filter stopped")
                return False

            now = time.monotonic()
            dt, previous = now - previous, now
            pose = tuple(read_pose())
            front_ir = tuple(node.v.prox.horizontal[:5])
            if (len(pose) != 3 or len(front_ir) != 5
                    or not all(math.isfinite(value) for value in (*pose, *front_ir))):
                # print("Pose or proximity readings are invalid")
                return False

            if max(front_ir) >= EMERGENCY_IR:
                recoveries += 1
                if recoveries > MAX_RECOVERIES:
                    # print(f"Emergency stop: still too close after "
                    #       f"{MAX_RECOVERIES} recoveries, front IR {front_ir}")
                    return False
                rear_ir = tuple(node.v.prox.horizontal[5:7])
                if rear_ir and max(rear_ir) > 2000:
                    # print("Emergency stop: obstacle in front and behind")
                    return False

                # print(f"Too close to obstacle (front IR {front_ir}), "
                #       f"backing up and turning ({recoveries}/{MAX_RECOVERIES})")
                await stop_waypoint()
                pass_start = None

                # 1) Reverse straight to open up some space.
                await set_speed(BACKUP_SPEED, BACKUP_SPEED)
                await asyncio.sleep(BACKUP_TIME)

                # 2) Turn on the spot, away from the side reading higher.
                side = (front_ir[3] + front_ir[4]) - (front_ir[0] + front_ir[1])
                if side > 0:    # obstacle on the right: turn left
                    await set_speed(-TURN_SPEED, TURN_SPEED)
                else:           # obstacle on the left (or dead ahead): turn right
                    await set_speed(TURN_SPEED, -TURN_SPEED)
                await asyncio.sleep(TURN_TIME)
                await set_speed(0, 0)

                # Stay in avoidance mode and don't count the pause as "clear".
                steering.active = True
                steering.clear_time = 0.0
                steering.turn_side = 0
                previous = time.monotonic()
                continue

            was_avoiding = steering.active
            avoiding = steering.update_mode(front_ir, dt)
            # if avoiding != was_avoiding:
                # print("Avoiding obstacle" if avoiding else "Resuming waypoint tracking")

            if was_avoiding and not avoiding:
                recoveries = 0
                # IR is clear, but the front sensors can't see the obstacle's
                # corner beside the robot. Drive straight on a bit first.
                pass_start = pose[:2]
                # print(f"Clear of obstacle, driving on {PASS_DISTANCE:.0f} mm")

            if pass_start is not None:
                if avoiding:
                    pass_start = None  # obstacle seen again; back to avoidance
                elif map_dist(pose[:2], pass_start) >= PASS_DISTANCE:
                    pass_start = None
                    # Now rejoin the global path at its closest point instead of
                    # heading for the next waypoint.
                    return_point, waypoint_index = plan_return(
                        global_path, pose, waypoint_index
                    )
                    rp = (None if return_point is None
                          else (round(float(return_point[0])), round(float(return_point[1]))))
                    # print(f"Rejoin: {len(global_path)} path points, next waypoint "
                    #       f"{waypoint_index}, pose ({pose[0]:.0f}, {pose[1]:.0f}), "
                    #       f"return point {rp}")
                else:
                    await stop_waypoint()
                    await set_speed(PASS_SPEED, PASS_SPEED)
                    await asyncio.sleep(0.1)
                    continue

            target = (return_point if return_point is not None
                      else global_path[waypoint_index])

            if go_to is not None:
                if avoiding:
                    await stop_waypoint()
                    error = angle_to_waypoint(pose, target)
                    await set_speed(*steering.wheel_targets(front_ir, error))
                elif waypoint_task is None:
                    await set_speed(0, 0)
                    waypoint_task = asyncio.create_task(go_to(target))
                elif waypoint_task.done():
                    task = waypoint_task
                    waypoint_task = None
                    if not task.result():
                        return False
                    if return_point is not None:
                        return_point = None  # back on the path; continue to waypoint
                    elif waypoint_index == last_index:
                        return True
                    else:
                        waypoint_index += 1

                await asyncio.sleep(0.1)
                continue

            if map_dist(pose[:2], target) <= ARRIVAL_TOLERANCE:
                if return_point is not None:
                    return_point = None
                elif waypoint_index == last_index:
                    # print("Goal reached")
                    return True
                else:
                    waypoint_index += 1
                target = (return_point if return_point is not None
                          else global_path[waypoint_index])

            error = angle_to_waypoint(pose, target)
            wheels = (steering.wheel_targets(front_ir, error)
                      if avoiding else waypoint_wheels(error))
            await set_speed(*wheels)
            await asyncio.sleep(0.1)

        # print("Navigation timed out")
        return False
    finally:
        try:
            try:
                await stop_waypoint()
            finally:
                await set_speed(0, 0)
        finally:
            if filter_task is not None:
                await kf.stop_kalman(filter_task)