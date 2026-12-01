from turtle import heading

import numpy as np 
import asyncio
import math
from kalman_filter import *
import time

from local_navigation import LocalNavigation, State
from return_to_path import return_to_path


# Big variables 

MAX_THYMIO_SPEED = 500
SPEED_TO_MM_S = 0.335    # [Thymio raw unit -> mm/s] -> tune it on our robot (~0.3-0.4) TUNING
WHEEL_BASE = 95.0   # [mm] -> distance between wheels -> tune it on our robot TUNING




def clip(x, lo, hi):
    return max(lo, min(hi, x))

# ================== Local Navigation Controller class =======================

class ObstacleDetected(Exception):
    pass
    
# ================== Motion Controller class =======================

class MotionController:
    
    def __init__(self, node, ekf, v=50, dt = 0.05, timeout = 60, angle_tol = math.radians(3), distance_tol = 15.0 , max_attempts = 3, turn_gain = 2.0, turn_w_min = 0.15, turn_w_max = 1.0, head_gain = 2.0, head_w_max = 0.8, cross_track_gain = 0.005, realign_angle = math.radians(35), slow_dist = 6.0):
        
        self.node = node 
        self.ekf = ekf
        self.v = v 
        
        self.dt = dt # [s] speed of controller (between commands)
        self.timeout = timeout # [s] shuts down if no command after timeout s
        
        self.angle_tol = angle_tol # [rad] angle tolerance 
        self.distance_tol = distance_tol # [mm] distance tolerance
        self.max_attempts = max_attempts # max attemps to go from one node to the other
        
        self.turn_gain = turn_gain # [rad/s] gain for w when turning
        self.turn_w_min = turn_w_min # [rad/s]
        self.turn_w_max = turn_w_max # [rad/s]
        
        self.head_gain = head_gain # [rad/s] gain for w when correcting heading while driving straight
        self.head_w_max = head_w_max # [rad/s]
        
        self.cross_track_gain = cross_track_gain 
        self.realign_angle = realign_angle # [rad] diff of headings after which we realign the thymio whne it was driving straight
        self.slow_dist = slow_dist # [mm] distance from target at which the thymio starts to slow down
        self.local_nav = LocalNavigation() # creates an instance of the Local Navigation controller
        
    # ---------- helpers ----------

    def pose(self):
        return np.asarray(self.ekf.x).reshape(-1).copy()       
    
    async def set_speed(self, left, right):
        
        await self.node.set_variables({
            "motor.left.target": [int(left)],
            "motor.right.target": [int(right)]
        })
        
    async def stop(self):
        await self.set_speed(0, 0)
        
       
    async def command_velocity(self, v, w):
        
        v_left = v - (WHEEL_BASE / 2) * w
        v_right = v + (WHEEL_BASE / 2) * w

        left_motor = v_left / SPEED_TO_MM_S
        right_motor = v_right / SPEED_TO_MM_S

        await self.set_speed(left_motor, right_motor)

        # ---------- LOCAL NAVIGATION: OBSTACLE DETECTION ----------

    def check_obstacle(self):
    
        proximity = list(self.node.v.prox.horizontal)
        pose = tuple(self.pose())

        # Validate measurements
        if len(proximity) < 7:
            self.local_nav.state = State.STOPPED
            raise ObstacleDetected()
    
        if len(pose) != 3 or not np.all(np.isfinite(pose)):
            self.local_nav.state = State.STOPPED
            raise ObstacleDetected()
        
        # Check the existing Local Navigation FSM
        self.local_nav.update(
            proximity=proximity,
            robot_pose=pose,
            normal_command=(0, 0),
            can_return=max(proximity) < 300
        )

        # Interrupt normal navigation if necessary
        if self.local_nav.state != State.FOLLOW_PATH:
            raise ObstacleDetected()  
    
    # ---------- motion ----------
    
    
    async def turn_to(self, heading):
        """
        Rotate in place until the EKF heading is within angle_tol of heading.
        """
        
        loop = asyncio.get_event_loop()
        t_end = loop.time() + self.timeout
        try:
            while loop.time() < t_end:
                self.check_obstacle()
                err = wrap(heading - self.pose()[2])
                if abs(err) < self.angle_tol:
                    return True
                w = clip(self.turn_gain * abs(err), self.turn_w_min, self.turn_w_max)
                await self.command_velocity(0.0, math.copysign(w, err))
                await asyncio.sleep(self.dt)
            return False
        finally:
            await self.stop()
            await asyncio.sleep(0.2)        


    async def drive_to(self, target):
        """
        Drive toward target while steering back onto the straight line.
        Returns 'reached' or 'realign' (heading drifted too far).
        """
        
        tx, ty = target
        x0, y0, _ = self.pose()
        leg = math.atan2(ty - y0, tx - x0)
        ux, uy = math.cos(leg), math.sin(leg)
        
        t_end = asyncio.get_event_loop().time() + self.timeout
        try:
            while asyncio.get_event_loop().time() < t_end:
                # LOCAL NAVIGATION: Check obstacles
                self.check_obstacle()

                x, y, th = self.pose()
                dx, dy = tx - x, ty - y
                distance = math.hypot(dx, dy)
                
                if distance < self.distance_tol:
                    return "reached"

                remaining = dx * ux + dy * uy
                if remaining <= 0:
                    return "realign"
                
                cross_track = ( -(x - x0) * math.sin(leg) +(y - y0) * math.cos(leg))
                correction = math.atan(self.cross_track_gain * cross_track)
                desired = wrap(leg - correction)

                err = wrap(desired - th)
                if abs(err) > self.realign_angle:
                    return "realign"


                w = clip(self.head_gain * err, -self.head_w_max, self.head_w_max)
                v = self.v * clip(distance / self.slow_dist, 0.2, 1.0)
                
                await self.command_velocity(v, w)
                await asyncio.sleep(self.dt)
                
            return "timeout"
       
        finally:
            await self.stop()
            await asyncio.sleep(0.2)
       

    async def go_to(self, target):
        tx, ty = target
        for attempt in range(self.max_attempts):
            x, y, _ = self.pose()
            if math.hypot(tx - x, ty - y) < self.distance_tol:
                return True
            heading = math.atan2(ty - y, tx - x)
            turned = await self.turn_to(heading)
            if not turned:
                print(f"Turn failed on attempt {attempt + 1}")
                continue
            result = await self.drive_to(target)
            if result == "reached":
                return True
            if result == "timeout":
                print(f"Drive timeout on attempt {attempt + 1}")
            elif result == "realign":
                print(f"Realigning on attempt {attempt + 1}")
        x, y, _ = self.pose()
        return math.hypot(tx - x, ty - y) < self.distance_tol

    # ---------- Local Navigation: Obstacle avoidance ----------
    async def avoid_obstacle(self, global_path, client):
        start = time.monotonic()
        previous_state = None
        try:
            while time.monotonic() - start < self.timeout:
                pose = tuple(self.pose())
                proximity = list(
                    self.node.v.prox.horizontal
                )

                # Validate measurements
                if (
                    len(proximity) < 7
                    or len(pose) != 3
                    or not np.all(np.isfinite(pose))
                ):

                    print("Invalid measurements")
                    return False

                # Execute Local Navigation FSM
                left, right = self.local_nav.update(
                    proximity=proximity,
                    robot_pose=pose,
                    normal_command=(0, 0),
                    can_return=max(proximity) < 300
                )

                # Print state transitions
                if self.local_nav.state != previous_state:

                    print(
                        "Local Navigation:",
                        self.local_nav.state.name
                    )

                    previous_state = self.local_nav.state

                # Safety stop
                if self.local_nav.state == State.STOPPED:

                    print("Safety stop")
                    return False

                # Return to global path
                if self.local_nav.return_requested:

                    await self.stop()

                    success = await return_to_path(
                        global_path,
                        pose,
                        self.set_speed,
                        client,
                        self.node,
                        v=30
                    )

                    if success:

                        self.local_nav.reset()

                        print("Returned to global path")

                    else:

                        print("Return to path failed")

                    return success

                # Execute Local Navigation motor commands
                await self.set_speed(left, right)

                await client.sleep(self.dt)

            print("Obstacle avoidance timeout")

            return False

        finally:

            await self.stop()
    

    async def follow_traj(self, trajectory, client):

        await self.stop()
        if len(trajectory) < 2:
            print("Invalid trajectory")
            return False

        await self.node.wait_for_variables({"prox.horizontal"})
        self.local_nav.reset()

        try:
            for i, node in enumerate(trajectory):

                segment = trajectory[max(0, i-1):i+1]
                avoidance_count = 0

                while True:

                    try:
                        ok = await self.go_to(node)
                        break

                    except ObstacleDetected:

                        await self.stop()

                        if self.local_nav.state == State.STOPPED:
                            return False

                        avoidance_count += 1

                        if avoidance_count > 3 or len(segment) < 2:
                            return False

                        ok = await self.avoid_obstacle(segment, client)

                        if not ok:
                            return False

                print(f"Node {i} {tuple(node)}: "
                    f"{'reached' if ok else 'MISSED'} "
                    f"pose={self.pose().round(1)}")

                if not ok:
                    return False

            return True

        finally:
            await self.stop()
                  
# ======================= Usage ====================================


# task = await kalman.start_kalman(node)
# mc = MotionController(node, kalman.ekf)      
# try:
#     await mc.follow_traj(trajectory, client)
# finally:
#     await mc.stop()
#     log = await kalman.stop_kalman(task)


