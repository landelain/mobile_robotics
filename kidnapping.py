import numpy as np 
import asyncio
from Vision import *
from kalman_filter import *
from VisibilityGraph import *
import motion_control


# variables

GROUND_LIFT_THRESH = 50     # prox.ground.reflected below this on BOTH sensors = in the air
LIFT_SAMPLES       = 5      # consecutive samples before declaring "kidnapped"
LAND_SAMPLES       = 15     # consecutive good samples before declaring "landed"
POLL_DT            = 0.05   # s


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
        
    mc = motion_control.MotionController(node, ekf, v=50, turn_w_max=1.5, turn_w_min=0.15)
    
    try:
        print("starting motion controller...")
        await mc.follow_reactive_traj(coords)
        #await mc.follow_traj(coords)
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
        print("landed, reruns global nav, restart kalman, restart")