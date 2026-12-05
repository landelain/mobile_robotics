import numpy as np 
import asyncio
import math
from kalman_filter import *
from Vision import *
from VisibilityGraph import *
from reactive_navigation import follow_reactive_path



# variables for motion controller

MAX_THYMIO_SPEED = 500
SPEED_TO_MM_S = 0.335    
WHEEL_BASE = 95.0   


# variables for kidnapping

GROUND_LIFT_THRESH = 50     
LIFT_SAMPLES       = 5      # consecutive samples before declaring "kidnapped"
LAND_SAMPLES       = 15     # consecutive good samples before declaring "landed"
POLL_DT            = 0.05   # resampling time for watcher [s]





def clip(x, lo, hi):
    return max(lo, min(hi, x))
    
    
    
# ================== Motion Controller class =======================


class MotionController:
    
    def __init__(self, node, ekf, v=50, dt = 0.05, timeout = 60, angle_tol = math.radians(3), distance_tol = 20.0 , max_attempts = 3, turn_gain = 0.8, turn_w_min = 0.15, turn_w_max = 1.0, head_gain = 2.0, head_w_max = 0.2, cross_track_gain = 0.005, realign_angle = math.radians(35), slow_dist = 6.0):
        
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
        
    
    # ---------- motion ----------
    
    
    async def turn_to(self, heading):
        
        loop = asyncio.get_event_loop()
        t_end = loop.time() + self.timeout
        try:
            while loop.time() < t_end:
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
                
                cross_track = ( -(x - x0) * uy +(y - y0) * ux)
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
    


    async def follow_reactive_traj(self, trajectory):
        if len(trajectory) == 0:
            raise ValueError("Global planner returned an empty path")

        # The first point is the planner's start position.
        start_index = 1 if len(trajectory) > 1 else 0
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 120.0

        for i in range(start_index, len(trajectory)):
            target = trajectory[i]
            ok = await follow_reactive_path(
                [target],
                self.set_speed,
                self.node,
                timeout=deadline - loop.time(),
                read_pose=self.pose,
                go_to=self.go_to,
            )
            printtarget = (round(target[0], 2), round(target[1], 2))
            print(f"Node {i} {printtarget}: {'reached' if ok else 'MISSED'}")
            if not ok:
                return False

        return True
        

# =============== Motion Control with kidnapping ===================


# ------ helpers -----------

def ground(node):
    return list(node.v.prox.ground.reflected)


def airborne(node):
    left, right = ground(node)
    return left < GROUND_LIFT_THRESH and right < GROUND_LIFT_THRESH


async def wait_for_kidnap(node):
    print("starting kidnapping watcher...")
    count = 0
    while True:
        count = count + 1 if airborne(node) else 0
        if count >= LIFT_SAMPLES:
            return
        await asyncio.sleep(POLL_DT)


async def wait_for_landing(node, client):
    count, last = 0, None
    while True:
        count = count + 1 if not airborne(node) else 0
        if count >= LAND_SAMPLES:
            return
        await client.sleep(POLL_DT)
        # await asyncio.sleep(POLL_DT)



# ---- main functions ---------


async def run_mission(node, coords):
    
    print("starting Kalman...")
    task, ekf = await start_kalman(node)
    
    print("starting live camera...")
    global_path = [tuple(p) for p in coords]
    start_live_camera_new(global_path, lambda : ekf)
        
    mc = MotionController(node, ekf, v=50, turn_w_max=1.5, turn_w_min=0.15)
    
    try:
        print("starting motion controller...")
        await mc.follow_reactive_traj(coords)
    finally:
        await mc.stop()
        log = await stop_kalman(task)
        stop_live_camera()
        
        # some kalman metrics overview
        
        dts = np.diff(log["t"])
        print("kalman frequency : ", round(1/np.median(dts), 2), "Hz", round(dts.max(), 2), "s")
        
        logt, logz = np.array(log["t"]), np.array(log["z"])
        idx = np.argwhere(np.logical_not(np.isnan(logz[:, 0])))
        cam_freq = 1/np.diff(logt[idx][:, 0]).mean()
        # print("camera frequency : ", round(cam_freq, 2), " Hz")
  


async def start_watched_mission(node, client, obstacles, goal):
    await node.wait_for_variables({"prox.ground.reflected"})

    while True:
        
        start = tuple(get_current_thymio_pose()[:2])
        path, coords = run_global_nav(start, goal, obstacles, False)  
        
        if coords is None:
            print("No path found for global navigation")
            return  
          
        mission  = asyncio.create_task(run_mission(node, coords))
        watch = asyncio.create_task(wait_for_kidnap(node))

        done, _ = await asyncio.wait({mission, watch}, return_when=asyncio.FIRST_COMPLETED)

        if mission in done:
            watch.cancel()
            await mission         
            print("goal reached !")
            return

        # kidnapped
        print("Kidnapping detected...")
        mission.cancel()
        try:
            await mission          
        except asyncio.CancelledError:
            pass

        await node.set_variables({"motor.left.target": [0], "motor.right.target": [0]})

        print("waiting for thymio to be put down...")
        
        await node.watch(variables=True)   
        await node.wait_for_variables({"prox.ground.reflected"})

        await wait_for_landing(node, client)
        await asyncio.sleep(1.0)   
        print("landed, reruns global nav, restart kalman, restart live camera")

