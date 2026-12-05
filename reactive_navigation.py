"""Follow a global waypoint route with reactive IR obstacle avoidance."""

import asyncio
import math
import time

def angle_to_waypoint(pose, waypoint):
    x, y, heading = pose
    error = math.atan2(waypoint[1] - y, waypoint[0] - x) - heading
    return math.atan2(math.sin(error), math.cos(error))


class ReactiveSteering:
    """Use front IR measurements and the active waypoint to steer."""

    def __init__(self):
        self.active = False
        self.clear_time = 0.0
        self.turn_side = 0

    def update_mode(self, front_ir, dt):
        strongest = max(front_ir)
        if strongest > 2000:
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


async def follow_reactive_path(
    global_path, set_speed, node, timeout=120.0, *, read_pose=None, go_to=None
):
    import kalman_filter as kf

    """Follow planner coordinates in mm using the EKF pose (heading in rad)."""
    if len(global_path) == 0:
        raise ValueError("Global planner returned an empty path")

    steering = ReactiveSteering()
    waypoint_index = 1 if len(global_path) > 1 else 0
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
                print("No initial pose from Vision")
                return False

            def read_pose():
                return pose_filter.x

        deadline = previous = time.monotonic()
        deadline += timeout
        while time.monotonic() < deadline:
            if filter_task is not None and filter_task.done():
                filter_task.result()
                print("Kalman filter stopped")
                return False

            now = time.monotonic()
            dt, previous = now - previous, now
            pose = tuple(read_pose())
            front_ir = tuple(node.v.prox.horizontal[:5])
            if (len(pose) != 3 or len(front_ir) != 5
                    or not all(math.isfinite(value) for value in (*pose, *front_ir))):
                print("Pose or proximity readings are invalid")
                return False

            if max(front_ir) >= 4000:
                print("Emergency stop: front IR threshold reached")
                return False

            was_avoiding = steering.active
            avoiding = steering.update_mode(front_ir, dt)
            if avoiding != was_avoiding:
                print("Avoiding obstacle" if avoiding else "Resuming waypoint tracking")

            target = global_path[waypoint_index]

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
                    if waypoint_index == len(global_path) - 1:
                        return True
                    waypoint_index += 1

                await asyncio.sleep(0.1)
                continue

            if math.dist(pose[:2], target) <= 20.0:
                if waypoint_index == len(global_path) - 1:
                    print("Goal reached")
                    return True
                waypoint_index += 1
                target = global_path[waypoint_index]

            error = angle_to_waypoint(pose, target)
            wheels = (steering.wheel_targets(front_ir, error)
                      if avoiding else waypoint_wheels(error))
            await set_speed(*wheels)
            await asyncio.sleep(0.1)

        print("Navigation timed out")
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
