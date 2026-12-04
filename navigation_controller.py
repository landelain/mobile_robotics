import math
import time
import asyncio
import numpy as np
import kalman_filter as kf

from local_navigation import LocalNavigation, State
from return_to_path import return_to_path
from Vision import show_live_camera


# Global path following controller
def global_command(pose, target):

    dx = target[0] - pose[0]
    dy = target[1] - pose[1]

    error = math.atan2(dy, dx) - pose[2]
    error = math.atan2(math.sin(error), math.cos(error))

    if abs(error) > math.radians(15):
        direction = 1 if error > 0 else -1
        return -60 * direction, 60 * direction

    correction = 50 * error

    return int(100 - correction), int(100 + correction)


# Integrated navigation controller
async def run_navigation(global_path, set_speed, client, node):

    local_nav = LocalNavigation()

    waypoint = 1
    tolerance = 20.0
    timeout = 120.0

    await set_speed(0, 0)
    await node.wait_for_variables({"prox.horizontal"})

    task = None
    live_task = None

    try:
        task = await kf.start_kalman(client, node)

        # Start live camera with path and Kalman uncertainty
        live_task = asyncio.create_task(
          show_live_camera(global_path, kf.ekf)
        )

        start = time.monotonic()

        while waypoint < len(global_path):

            if time.monotonic() - start > timeout:
                print("Navigation timeout")
                break

            if task.done():
                print("Kalman filter stopped")
                break

            # Read robot pose and sensors
            pose = tuple(kf.ekf.x.copy())
            proximity = list(node.v.prox.horizontal)

            if not np.all(np.isfinite(pose)) or len(proximity) < 7:
                print("Invalid measurements")
                break

            target = global_path[waypoint]

            # Check waypoint arrival
            distance = math.hypot(
                target[0] - pose[0],
                target[1] - pose[1]
            )

            if local_nav.state == State.FOLLOW_PATH:
                if distance < tolerance:
                    await set_speed(0, 0)
                    waypoint += 1
                    continue

            # Local navigation
            left, right = local_nav.update(
                proximity=proximity,
                robot_pose=pose,
                normal_command=global_command(pose, target),
                can_return=max(proximity) < 300
            )

            if local_nav.state == State.STOPPED:
                print("Safety stop")
                break

            # Return to path
            if local_nav.return_requested:

                await set_speed(0, 0)

                success = await return_to_path(
                    global_path[waypoint-1:],
                    pose,
                    set_speed,
                    client,
                    node,
                    v=30
                )

                if not success:
                    break

                local_nav.reset()

            else:
                await set_speed(left, right)

            await asyncio.sleep(0.1)

        if waypoint == len(global_path):
            print("GOAL REACHED")

    finally:
        await set_speed(0, 0)

        if live_task is not None:
            live_task.cancel()

            try:
                await live_task
            except asyncio.CancelledError:
                pass

        if task is not None:
            await kf.stop_kalman(task)

        print("Robot stopped")