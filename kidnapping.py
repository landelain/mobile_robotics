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


async def wait_for_landing(node):
    count = 0
    while True:
        count = count + 1 if not airborne(node) else 0
        if count >= LAND_SAMPLES:
            return
        await asyncio.sleep(POLL_DT)


# ---- main functions ---------


async def run_mission(node, global_path, coords):
    
    print("starting live camera...")
    start_live_camera_new(global_path)
    
    print("starting Kalman...")
    task, ekf = await start_kalman(node)
    mc = motion_control.MotionController(node, ekf, v=50)
    
    try:
        print("starting motion controller...")
        await mc.follow_traj(coords)
    finally:
        stop_live_camera()
        await mc.stop()
        log = await stop_kalman(task)
        
        dts = np.diff(log["t"])
        print(1/np.median(dts), "Hz", dts.max(), "s")


async def start_watched_mission(node, obstacles, goal):
    await node.wait_for_variables({"prox.ground.reflected"})

    while True:
        
        start = tuple(get_current_thymio_pose()[:2])
        global_path, coords = await run_global_nav(start, goal, obstacles)      

        mission  = asyncio.create_task(run_mission(node, global_path, coords))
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
        await wait_for_landing(node)
        await asyncio.sleep(1.0)   
        print("landed, reruns global nav, restart kalman, restart")