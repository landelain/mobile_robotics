import math
import time
import importlib
import local_navigation

importlib.reload(local_navigation)

from local_navigation import (
    LocalNavigation, State, CLEARANCE_DISTANCE
)

from return_to_path import return_to_path


async def set_speed(left, right):
    await node.set_variables({
        "motor.left.target": [int(left)],
        "motor.right.target": [int(right)]
    })

local_nav = LocalNavigation()

global_path = [(0, 0), (1000, 0)]

x, y, theta = 0.0, 0.0, 0.0
left, right = 0, 0

await set_speed(0, 0)

await node.wait_for_variables({"prox.horizontal"})

start = last = time.monotonic()
previous_state = None

try:
    while time.monotonic() - start < 60:

        now = time.monotonic()
        dt = now - last
        last = now

        # Estimate robot pose
        v = 0.335 * (left + right) / 2
        omega = 0.335 * (right - left) / 95

        x += v * math.cos(theta + omega * dt / 2) * dt
        y += v * math.sin(theta + omega * dt / 2) * dt
        theta += omega * dt

        robot_pose = (x, y, theta)
        proximity = list(node.v.prox.horizontal)

        # Obstacle avoidance
        left, right = local_nav.update(
            proximity=proximity,
            robot_pose=robot_pose,
            normal_command=(100, 100),
            can_return=False
        )

        if local_nav.state != previous_state:
            print(local_nav.state.name)
            previous_state = local_nav.state

        if local_nav.state == State.STOPPED:
            break

        # Hand over to return_to_path
        if local_nav.state == State.CLEAR_OBSTACLE:

            travelled = math.dist(
                (x, y), local_nav.clearance_start
            )

            if travelled >= CLEARANCE_DISTANCE:

                await set_speed(0, 0)

                print("RETURN_TO_PATH")

                # Confirm the actual route is clear.
                # Remove the box for an isolated test.
                # if input("Return route clear? (yes/no): ").strip().lower() != "yes":
                #    break

                success = await return_to_path(
                    global_path,
                    robot_pose,
                    set_speed,
                    client,
                    node,
                    v=30
                )

                print("Return completed:", success)

                if success:
                    local_nav.reset()

                    # Continue forward for a short test
                    for _ in range(30):
                        proximity = list(node.v.prox.horizontal)

                        if max(proximity[:5]) > 1600:
                            break

                        await set_speed(100, 100)
                        await client.sleep(0.1)

                break

        await set_speed(left, right)
        await client.sleep(0.1)

finally:
    await set_speed(0, 0)
    print("Robot stopped")