import numpy as np 
import asyncio
import math
from kalman_filter import *



# Big variables 

MAX_THYMIO_SPEED = 500




def clip(x, lo, hi):
    return max(lo, min(hi, x))
    
    
    
# ================== Motion Controller class =======================


class MotionController:
    
    def __init__(self, node, v, ekf, dt, timeout, angle_tol, distance_tol, target_closeness, max_attempts, turn_gain, turn_w_min, turn_w_max, head_gain, head_w_max, cross_track_gain, realign_angle, slow_dist):
        
        self.node = node 
        self.v = v 
        self.ekf = ekf
        
        self.dt = dt # [s] speed of controller (between commands)
        self.timeout = timeout # [s] shuts down if no command after timeout s
        
        self.angle_tol = angle_tol # [rad] angle tolerance 
        self.distance_tol = distance_tol # [mm] distance tolerance
        self.target_closeness = target_closeness # [mm] distance at which we switch to desired heading = leg
        self.max_attempts = max_attempts # max attemps to go from one node to the other
        
        self.turn_gain = turn_gain # [rad/s] gain for w when turning
        self.turn_w_min = turn_w_min # [rad/s]
        self.turn_w_max = turn_w_max # [rad/s]
        
        self.head_gain = head_gain # [rad/s] gain for w when correcting heading while driving straight
        self.head_w_max = head_w_max # [rad/s]
        
        self.cross_track_gain = cross_track_gain 
        self.realign_angle = realign_angle # [rad] diff of headings after which we realign the thymio whne it was driving straight
        self.slow_dist = slow_dist # [mm] distance from target at which the thymio starts to slow down
        
        
    # ---------- helpers ----------

    def pose(self):
        return self.ekf.x.copy()       
    
    async def set_speed(self, left, right):
        await self.node.set_variables({
            "motor.left.target": [int(left)],
            "motor.right.target": [int(right)]
        })
        
    async def stop(self):
        await self.set_speed(0, 0)
       
    
    # ---------- motion ----------
    
    
    async def turn_to(self, heading):
        """
        Rotate in place until the EKF heading is within angle_tol of heading.
        """
        
        loop = asyncio.get_event_loop()
        t_end = loop.time() + self.timeout
        try:
            while loop.time() < t_end:
                err = wrap(heading - self.pose()[2])
                if abs(err) < self.angle_tol:
                    return True
                w = clip(self.turn_gain * abs(err), self.turn_w_min, self.turn_w_max)
                await self.set_speed(0.0, math.copysign(w, err))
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
                v = self.v * clip(distance / self.slow_dist,0.2, 1.0)
                
                await self.set_speed(v, w)
                await asyncio.sleep(self.dt)
                
            return "timeout"
        finally:
            await self.stop()
            await asyncio.sleep(0.2)
       
       
    async def go_to(self, target):
        tx, ty = target
        for _ in range(self.max_attempts):
            x, y, _ = self.pose()
            if math.hypot(tx - x, ty - y) < self.distance_tol:
                return True
            await self.turn_to(math.atan2(ty - y, tx - x))
            await self.drive_to(target)
        x, y, _ = self.pose()
        return math.hypot(tx - x, ty - y) < self.distance_tol


    async def follow_traj(self, targets):
        for i, node in enumerate(targets):
            ok = await self.go_to(node)
            print(f"Node {i} {tuple(node)}: {'reached' if ok else 'MISSED'} pose={self.pose().round(1)}")
            if not ok:
                break
            
            
# ======================= Usage ====================================


# task = await kalman.start_kalman(node)
# mc = MotionController(node, kalman.ekf)      
# try:
#     await mc.follow(trajectory)
# finally:
#     await mc.stop()
#     log = await kalman.stop_kalman(task)


