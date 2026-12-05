from pathlib import Path
import math
import cv2
import numpy as np
import matplotlib.pyplot as plt
import platform
import asyncio, threading
import time

import ipywidgets as widgets
from IPython.display import display


TERRAIN_WIDTH_MM = 1159.0
TERRAIN_HEIGHT_MM = 796.0
PIXELS_PER_MM = 1.0
MAP_WIDTH = round(TERRAIN_WIDTH_MM * PIXELS_PER_MM)
MAP_HEIGHT = round(TERRAIN_HEIGHT_MM * PIXELS_PER_MM)
BORDER_MARGIN_MM = 5

MARKER_ROBOT = 4
MARKER_GOAL = 5
#CHANGE CAMERA INDEX DEPENDING ON COMPUTER
CAMERA_INDEX = None
if platform.system() == "Windows":
    CAMERA_BACKEND = cv2.CAP_DSHOW
    CAMERA_INDEX = 1
    print("test=1")
elif platform.system() == "Darwin":
    CAMERA_BACKEND = cv2.CAP_AVFOUNDATION
    CAMERA_INDEX = 0
    print("test=0") 
else:
    CAMERA_BACKEND = cv2.CAP_ANY
CAPTURE_NEW_IMAGE = False
IMAGE_PATH = Path('terrain_reference.jpg')
OUTPUT_IMAGE = Path('navigation_annotated.png')

ROBOT_LENGTH_MM = 110.0
ROBOT_WIDTH_MM = 110.0
ROBOT_EXTRA_MARGIN_MM = 15.0
MARKER_MARGIN_MM = 10.0
DARK_THRESHOLD = 80
MIN_OBSTACLE_AREA_MM2 = 1000.0
RECTANGULARITY_MIN = 0.65
MIN_SIDE_COVERAGE = 0.40
SIDE_DISTANCE_RATIO = 0.15
CORNER_DISTANCE_RATIO = 0.20

camera = None



EXPOSURE_VALUE = -6        # Windows/DSHOW: typically -13..-1 (log2 seconds). Lower = darker
AUTO_EXPOSURE_OFF = True
BRIGHTNESS_VALUE = None    # optional, e.g. 0..255 depending on camera
GAMMA_FALLBACK = 1.5       # >1 darkens in software (set to 1.0 to disable)

def configure_camera(cam):
    """Try to lock exposure on the camera. Drivers differ, so each call is best-effort."""
    system = platform.system()

    if AUTO_EXPOSURE_OFF:
        if system == "Windows":
            # DSHOW: 0.25 = manual mode, 0.75 = auto
            cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        elif system == "Linux":
            # V4L2: 1 = manual, 3 = auto (aperture priority)
            cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        else:
            # macOS/AVFoundation: usually ignored
            cam.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0)

    cam.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE_VALUE)

    if BRIGHTNESS_VALUE is not None:
        cam.set(cv2.CAP_PROP_BRIGHTNESS, BRIGHTNESS_VALUE)

    print("Exposure now:", cam.get(cv2.CAP_PROP_EXPOSURE),
          "| Auto exposure:", cam.get(cv2.CAP_PROP_AUTO_EXPOSURE))


def apply_gamma(frame, gamma=GAMMA_FALLBACK):
    """Software darkening fallback when the driver ignores exposure settings."""
    if gamma == 1.0:
        return frame
    table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(frame, table)





def start_camera():
    global camera

    if camera is not None and camera.isOpened():
        return

    camera = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)

    if not camera.isOpened():
        camera.release()
        camera = None
        raise RuntimeError("Camera unavailable")

    configure_camera(camera)


aruco = cv2.aruco
dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
detector = aruco.ArucoDetector(dictionary, aruco.DetectorParameters())


#this big function takes a picture and computes the positions of everything
def initialize_vision(capture_new_image=None):
    global img, marker_shapes, H, H_mm, terrain_corrected
    global obstacle_data, obstacles_px, robot_pose, goal_pose, pixel_to_mm, map_px_to_mm
    if capture_new_image is not None:
        global CAPTURE_NEW_IMAGE
        CAPTURE_NEW_IMAGE = capture_new_image
    if CAPTURE_NEW_IMAGE:
        camera = cv2.VideoCapture(CAMERA_INDEX, CAMERA_BACKEND)
        if not camera.isOpened():
            camera.release()
            raise RuntimeError('Camera unavailable')
        configure_camera(camera)
        try:
            for _ in range(60):
                ok, frame = camera.read()
            if not ok:
                raise RuntimeError('Camera capture failed')
            img = apply_gamma(frame.copy())
            
        finally:
            camera.release()
        if not cv2.imwrite(str(IMAGE_PATH), img):
            raise RuntimeError('Could not save reference image')
    elif IMAGE_PATH.exists():
        img = cv2.imread(str(IMAGE_PATH))
        if img is None:
            raise RuntimeError('Could not load reference image')
    elif 'img' not in globals() or not isinstance(img, np.ndarray):
        raise FileNotFoundError('No reference image. Set CAPTURE_NEW_IMAGE=True or provide terrain_reference.jpg')
    plt.figure(figsize=(11, 7))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title('Image de référence — pixels caméra')
    
    marker_corners, marker_ids, _ = detector.detectMarkers(img)
    marker_shapes = {}
    if marker_ids is not None:
        for corners, marker_id in zip(marker_corners, marker_ids.flatten()):
            marker_shapes[int(marker_id)] = corners[0].astype(np.float32)

    # Marker IDs: 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right.
    required = [2, 3, 1, 0]
    missing = [i for i in required if i not in marker_shapes]
    if missing:
        raise RuntimeError(f'Missing calibration markers: {missing}')

    source = np.float32([marker_shapes[i].mean(axis=0) for i in required])
    target_mm = np.float32([
        [0, 0],
        [TERRAIN_WIDTH_MM, 0],
        [TERRAIN_WIDTH_MM, TERRAIN_HEIGHT_MM],
        [0, TERRAIN_HEIGHT_MM]
    ])
    H_mm = cv2.getPerspectiveTransform(source, target_mm)

    def pixel_to_mm(x, y):
        p = np.float32([[[x, y]]])
        result = cv2.perspectiveTransform(p, H_mm)[0, 0]
        return float(result[0]), float(result[1])
    
    #calculation of goal position
    goal_pose = None

    if MARKER_GOAL in marker_shapes:
        pts = marker_shapes[MARKER_GOAL]
        x, y = pixel_to_mm(*pts.mean(axis=0))

        goal_pose = {
            'x_mm': x,
            'y_mm': y
        }

    # Rectified image uses downward-positive image Y.
    target_px = np.float32([
        [0, MAP_HEIGHT - 1],
        [MAP_WIDTH - 1, MAP_HEIGHT - 1],
        [MAP_WIDTH - 1, 0],
        [0, 0]
    ])
    H = cv2.getPerspectiveTransform(source, target_px)
    terrain_corrected = cv2.warpPerspective(
        img, H, (MAP_WIDTH, MAP_HEIGHT)
    )

    def map_px_to_mm(x, y):
        return (
            float(x * TERRAIN_WIDTH_MM / (MAP_WIDTH - 1)),
            float((MAP_HEIGHT - 1 - y) * TERRAIN_HEIGHT_MM / (MAP_HEIGHT - 1))
        )

    exclusion_mask = np.zeros(
        (MAP_HEIGHT, MAP_WIDTH), dtype=np.uint8
    )

    # Exclude ArUco markers
    for pts in marker_shapes.values():
        pts_map = cv2.perspectiveTransform(
            pts.reshape(1, 4, 2), H
        )[0]

        cv2.fillConvexPoly(
            exclusion_mask,
            np.rint(pts_map).astype(np.int32),
            255
        )

    # Initial robot pose
    robot_pose = None

    if MARKER_ROBOT in marker_shapes:
        pts = marker_shapes[MARKER_ROBOT]
        x, y = pixel_to_mm(*pts.mean(axis=0))
        fx, fy = pixel_to_mm(*((pts[0] + pts[1]) / 2))

        robot_pose = {
            'x_mm': x,
            'y_mm': y,
            'theta_rad': math.atan2(fy - y, fx - x)
        }
    # Robot position and direction in rectified image
    robot_pts = marker_shapes[MARKER_ROBOT]

    center_px = robot_pts.mean(axis=0)
    front_px = (robot_pts[0] + robot_pts[1]) / 2

    center_map = cv2.perspectiveTransform(
        center_px.reshape(1, 1, 2).astype(np.float32), H
    )[0, 0]

    front_map = cv2.perspectiveTransform(
        front_px.reshape(1, 1, 2).astype(np.float32), H
    )[0, 0]

    forward = front_map - center_map
    forward = forward / np.linalg.norm(forward)

    right = np.array([-forward[1], forward[0]])
    half_l = (ROBOT_LENGTH_MM / 2 + ROBOT_EXTRA_MARGIN_MM) * PIXELS_PER_MM
    half_w = (ROBOT_WIDTH_MM / 2 + ROBOT_EXTRA_MARGIN_MM) * PIXELS_PER_MM

    footprint = np.array([
        center_map + sx * half_l * forward + sy * half_w * right
        for sx, sy in [(-1, -1), (-1, 1), (1, 1), (1, -1)]
        ])

    cv2.fillConvexPoly(
        exclusion_mask,
        np.rint(footprint).astype(np.int32),
        255
    )

    margin = max(1, round(MARKER_MARGIN_MM * PIXELS_PER_MM))
    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * margin + 1, 2 * margin + 1)
    )
    exclusion_mask = cv2.dilate(exclusion_mask, k)

    gray = cv2.cvtColor(terrain_corrected, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    _, binary = cv2.threshold(
        blurred, DARK_THRESHOLD, 255, cv2.THRESH_BINARY_INV
    )

    print("Automatic threshold:", DARK_THRESHOLD)
    binary[exclusion_mask > 0] = 0
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    obstacles_px = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < MIN_OBSTACLE_AREA_MM2 * PIXELS_PER_MM ** 2:
            continue
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        if rw <= 0 or rh <= 0:
            continue
        box = cv2.boxPoints(rect)
        margin = BORDER_MARGIN_MM * PIXELS_PER_MM

        # Ignore obstacles outside the terrain
        if (
            np.any(box[:, 0] < margin)
            or np.any(box[:, 0] > MAP_WIDTH - 1 - margin)
            or np.any(box[:, 1] < margin)
            or np.any(box[:, 1] > MAP_HEIGHT - 1 - margin)
        ):
            continue
        diagonal = np.hypot(rw, rh)
        pts = contour.reshape(-1, 2).astype(float)
        fill_ratio = area / (rw * rh)
        corner_distances = [np.min(np.linalg.norm(pts - c, axis=1)) / diagonal for c in box]
        coverages = []
        for j in range(4):
            samples = np.linspace(box[j], box[(j + 1) % 4], 30)
            d = np.linalg.norm(samples[:, None, :] - pts[None, :, :], axis=2).min(axis=1)
            coverages.append(float(np.mean(d < SIDE_DISTANCE_RATIO * diagonal)))
        if (fill_ratio >= RECTANGULARITY_MIN and
                max(corner_distances) <= CORNER_DISTANCE_RATIO and
                min(coverages) >= MIN_SIDE_COVERAGE):
            obstacles_px.append({'box': box, 'center': box.mean(axis=0)})

    obstacles_px.sort(key=lambda o: (float(o['center'][1]), float(o['center'][0])))
    obstacle_data = [
        {'id': i, 'points_mm': [map_px_to_mm(*p) for p in obs['box']]}
        for i, obs in enumerate(obstacles_px, start=1)
    ]
    print('Obstacles detected:', len(obstacle_data))
    annotated = terrain_corrected.copy()
    for obs, source_obs in zip(obstacle_data, obstacles_px):
        box = np.rint(source_obs['box']).astype(np.int32)
        cv2.polylines(annotated, [box], True, (0, 255, 0), 2)
        for j, (x, y) in enumerate(box, start=1):
            cv2.circle(annotated, (int(x), int(y)), 5, (0, 0, 255), -1)
            cv2.putText(annotated, f'{obs["id"]}.{j}', (int(x) + 6, int(y) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        cx, cy = np.rint(source_obs['center']).astype(int)
        cv2.putText(annotated, f'Obs {obs["id"]}', (int(cx), int(cy)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # show goal
    if MARKER_GOAL in marker_shapes:
        center = marker_shapes[MARKER_GOAL].mean(axis=0)
        center = cv2.perspectiveTransform(
            center.reshape(1, 1, 2), H
        )[0, 0]

        cx, cy = np.rint(center).astype(int)

        cv2.circle(annotated, (cx, cy), 7, (255, 0, 0), -1)
        cv2.putText(annotated, 'Goal', (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
    cv2.imwrite(str(OUTPUT_IMAGE), annotated)
    plt.figure(figsize=(13,8))
    plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
    plt.title('Carte annotée — 4 points par obstacle (voir valeurs en mm cellule 7)')
    plt.axis('off')
    plt.show()
    print('Image enregistrée :', OUTPUT_IMAGE.resolve())
    if MARKER_ROBOT in marker_shapes:
        center = cv2.perspectiveTransform(marker_shapes[MARKER_ROBOT].mean(axis=0).reshape(1, 1, 2), H)[0, 0]
        cx, cy = np.rint(center).astype(int)
        cv2.circle(annotated, (cx, cy), 7, (255, 0, 255), -1)
        cv2.putText(annotated, 'Thymio', (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    cv2.imwrite(str(OUTPUT_IMAGE), annotated)


def pixel_to_mm(x, y):
        p = np.float32([[[x, y]]])
        result = cv2.perspectiveTransform(p, H_mm)[0, 0]
        return float(result[0]), float(result[1])

def get_obstacles_pose():
    return [len(obstacle_data)] + [
        [(round(float(x), 2), round(float(y), 2)) for x, y in obs['points_mm']]
        for obs in obstacle_data
    ]


def get_initial_thymio_pose():
    if robot_pose is None:
        return None
    return [round(robot_pose[k], 2) for k in ('x_mm', 'y_mm', 'theta_rad')]

def get_goal_pose():
    if goal_pose is None:
        return None
    return [round(goal_pose[k], 2) for k in ('x_mm', 'y_mm')]

# def get_current_thymio_pose():
#     if camera is None or not camera.isOpened():
#         return None

#     ok, frame = camera.read()

#     if not ok:
#         return None
#     frame = apply_gamma(frame)

#     corners, ids, _ = detector.detectMarkers(frame)

#     if ids is None or MARKER_ROBOT not in ids.flatten():
#         return None

#     idx = int(np.where(ids.flatten() == MARKER_ROBOT)[0][0])
#     pts = corners[idx][0]

#     x, y = pixel_to_mm(*pts.mean(axis=0))
#     fx, fy = pixel_to_mm(*((pts[0] + pts[1]) / 2))

#     theta = math.atan2(fy - y, fx - x)

#     return [round(x, 2), round(y, 2), round(theta, 2)] # change here

def get_current_thymio_pose():
    if _live_thread is not None and _live_thread.is_alive():
        with _frame_lock:
            if _latest_pose is None:
                return None
            return _latest_pose.copy()          # computed by the worker

    # original behaviour when the live view is off
    if camera is None or not camera.isOpened():
        return None
    ok, frame = camera.read()
    if not ok:
        return None
    corners, ids, _ = detector.detectMarkers(apply_gamma(frame))
    return _pose_from_markers(corners, ids)

def show_thymio_goal():
    fig, ax = plt.subplots(figsize=(13, 8))

    ax.imshow(
        cv2.cvtColor(terrain_corrected, cv2.COLOR_BGR2RGB),
        extent=[0, TERRAIN_WIDTH_MM, 0, TERRAIN_HEIGHT_MM]
    )

    # Thymio position and orientation
    if robot_pose is not None:
        x = robot_pose['x_mm']
        y = robot_pose['y_mm']
        theta = robot_pose['theta_rad']

        ax.plot(x, y, 'ro', markersize=8)

        ax.arrow(
            x, y,
            80 * math.cos(theta),
            80 * math.sin(theta),
            color='red',
            width=3,
            head_width=18,
            length_includes_head=True
        )

        ax.annotate(
            f'Thymio\n'
            f'x = {x:.1f} mm\n'
            f'y = {y:.1f} mm\n'
            f'Angle = {theta:.2f} rad ({math.degrees(theta):.1f}°)',
            (x, y),
            xytext=(15, 15),
            textcoords='offset points',
            color='red',
            bbox=dict(facecolor='white', alpha=0.85)
        )

    # Goal position
    if goal_pose is not None:
        x = goal_pose['x_mm']
        y = goal_pose['y_mm']

        ax.plot(x, y, 'bo', markersize=8)

        ax.annotate(
            f'Goal\n'
            f'x = {x:.1f} mm\n'
            f'y = {y:.1f} mm',
            (x, y),
            xytext=(15, 15),
            textcoords='offset points',
            color='blue',
            bbox=dict(facecolor='white', alpha=0.85)
        )

    ax.set_xlabel('X [mm]')
    ax.set_ylabel('Y [mm]')
    ax.set_title('Thymio and Goal positions')
    ax.set_aspect('equal')
    plt.show()
    
    
# def live_camera_worker():
#     start_camera()

    
#     # Convert obstacle coordinates back to camera pixels
#     H_inv = np.linalg.inv(H)

#     obstacle_boxes = []

#     for obs in obstacles_px:
#         box = np.float32(obs['box']).reshape(1, 4, 2)

#         box_camera = cv2.perspectiveTransform(
#             box, H_inv
#         )[0]

#         obstacle_boxes.append(
#             np.rint(box_camera).astype(np.int32)
#         )

#     try:
#         while True:
#             ok, frame = camera.read()

#             if not ok:
#                 break
# # Draw static obstacles in green
#             for box in obstacle_boxes:
#                 cv2.polylines(
#                     frame, [box], True, (0, 255, 0), 2
#                 )

#             # Detect ArUco markers
#             corners, ids, _ = detector.detectMarkers(frame)

#             if ids is not None:
#                 for pts, marker_id in zip(corners, ids.flatten()):

#                     if marker_id == MARKER_ROBOT:
#                         color = (0, 0, 255)

#                     elif marker_id == MARKER_GOAL:
#                         color = (255, 0, 0)

#                     else:
#                         continue

#                     box = np.rint(pts[0]).astype(np.int32)

#                     cv2.polylines(
#                         frame, [box], True, color, 2
#                     )

#             cv2.imshow("Live camera", frame)

#             # Press Q or ESC to exit
#             key = cv2.waitKey(1) & 0xFF

#             if key == ord('q') or key == 27:
#                 break

#     finally:
#         cv2.destroyAllWindows()
    

# def show_live_camera():
#     live_thread = threading.Thread(target=live_camera_worker, daemon=True)
#     live_thread.start() 
    

# def stop_camera():
#     global camera

#     if camera is not None:
#         camera.release()
#         camera = None


_latest_frame = None
_latest_pose = None
_frame_lock = threading.Lock()
_live_stop = threading.Event()
_live_thread = None


def _pose_from_markers(corners, ids):
    if ids is None or MARKER_ROBOT not in ids.flatten():
        return None
    idx = int(np.where(ids.flatten() == MARKER_ROBOT)[0][0])
    pts = corners[idx][0]
    x, y = pixel_to_mm(*pts.mean(axis=0))
    fx, fy = pixel_to_mm(*((pts[0] + pts[1]) / 2))
    return [round(x, 2), round(y, 2), round(math.atan2(fy - y, fx - x), 2)]


def live_camera_worker():
    """Background thread: capture + detect only. No OpenCV GUI calls here."""
    global _latest_frame, _latest_pose
    try:
        H_inv = np.linalg.inv(H)
        obstacle_boxes = []
        for obs in obstacles_px:
            box = np.float32(obs['box']).reshape(1, 4, 2)
            box_camera = cv2.perspectiveTransform(box, H_inv)[0]
            obstacle_boxes.append(np.rint(box_camera).astype(np.int32))

        while not _live_stop.is_set():
            ok, frame = camera.read()
            if not ok:
                break
            frame = apply_gamma(frame)

            for box in obstacle_boxes:
                cv2.polylines(frame, [box], True, (0, 255, 0), 2)

            corners, ids, _ = detector.detectMarkers(frame)
            pose = _pose_from_markers(corners, ids)

            if ids is not None:
                for pts, marker_id in zip(corners, ids.flatten()):
                    if marker_id == MARKER_ROBOT:
                        color = (0, 0, 255)
                    elif marker_id == MARKER_GOAL:
                        color = (255, 0, 0)
                    else:
                        continue
                    cv2.polylines(frame, [np.rint(pts[0]).astype(np.int32)], True, color, 2)

            with _frame_lock:
                _latest_frame = frame
                _latest_pose = pose
    except Exception as e:
        print("Live camera worker error:", e)
    finally:
        _live_stop.set()


def draw_uncertainty_ellipse(frame, ekf):
    # Estimated position in mm
    center = ekf.x[:2].copy()

    P_xy = ekf.P[:2, :2].copy()
    P_xy = (P_xy + P_xy.T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(P_xy)
    eigenvalues = np.maximum(eigenvalues, 0)

    # 95% confidence ellipse
    radii = np.sqrt(5.991 * eigenvalues)
    angles = np.linspace(0, 2 * np.pi, 60)
    circle = np.array([np.cos(angles), np.sin(angles)])
    ellipse_mm = (
        eigenvectors @ np.diag(radii) @ circle
    ).T + center

    # Convert mm to camera pixels
    ellipse_px = cv2.perspectiveTransform(
        np.float32(ellipse_mm).reshape(-1, 1, 2),
        np.linalg.inv(H_mm)
    )
    ellipse_px = np.rint(ellipse_px).astype(np.int32)
    cv2.polylines(
        frame, [ellipse_px], True, (255, 0, 255), 2
    )
def draw_uncertainty_cone(frame, ekf):
    x, y, theta = ekf.x.copy()

    sigma_theta = np.sqrt(max(ekf.P[2, 2], 0))
    delta_theta = min(1.96 * sigma_theta, np.pi)
    length_cone = 150.0
    length_arrow = 100.0

    angles = np.linspace(
        theta - delta_theta,
        theta + delta_theta,
        60
    )

    arc = np.column_stack((
        x + length_cone * np.cos(angles),
        y + length_cone * np.sin(angles)
    ))

    cone_mm = np.vstack(([x, y], arc, [x, y]))
    H_mm_inv = np.linalg.inv(H_mm)

    cone_px = cv2.perspectiveTransform(
        np.float32(cone_mm).reshape(-1, 1, 2),
        H_mm_inv
    )
    cone_px = np.rint(cone_px).astype(np.int32)

    # Draw cone
    overlay = frame.copy()
    cv2.fillPoly(overlay, [cone_px], (255, 255, 0))
    cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
    cv2.polylines(frame, [cone_px], True, (255, 255, 0), 2)

    # Draw direction arrow
    arrow_mm = np.float32([
        [x, y],
        [x + length_arrow * np.cos(theta),
         y + length_arrow * np.sin(theta)]
    ]).reshape(-1, 1, 2)

    arrow_px = cv2.perspectiveTransform(arrow_mm, H_mm_inv)
    arrow_px = np.rint(arrow_px).astype(np.int32)

    cv2.arrowedLine(
        frame,
        tuple(arrow_px[0, 0]),
        tuple(arrow_px[1, 0]),
        (255, 255, 0),
        3,
        tipLength=0.2
    )
    
async def show_live_camera(coords=None, ekf=None):
    """Starts the capture thread and displays frames on the main thread."""
    global _live_thread

    # Convert path from mm to camera pixels
    path_camera = None

    if coords is not None and len(coords) >= 2:
        H_mm_inv = np.linalg.inv(H_mm)
        path_mm = np.float32(coords).reshape(-1, 1, 2)
        path_camera = cv2.perspectiveTransform(path_mm, H_mm_inv)
        path_camera = np.rint(path_camera).astype(np.int32)

    if _live_thread is None or not _live_thread.is_alive():
        _live_stop.clear()
        _live_thread = threading.Thread(
            target=live_camera_worker, daemon=True
        )
        _live_thread.start()

    try:
        while not _live_stop.is_set():
            with _frame_lock:
                frame = (
                    _latest_frame.copy()
                    if _latest_frame is not None else None
                )

            if frame is not None:

                # Draw global path
                if path_camera is not None:
                    cv2.polylines(
                        frame, [path_camera], False,
                        (0, 255, 255), 3
                    )

                # Draw Kalman uncertainty ellipse
                if ekf is not None:
                    draw_uncertainty_ellipse(frame, ekf)

                cv2.imshow("Live camera", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord('q') or key == 27:
                _live_stop.set()
                break

            await asyncio.sleep(0.03)

    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def stop_live_camera():
    global _live_thread
    _live_stop.set()
    if _live_thread is not None:
        _live_thread.join(timeout=2)
        _live_thread = None


def stop_camera():
    global camera
    stop_live_camera()
    if camera is not None:
        camera.release()
        camera = None
        
    

# ====================================================


def display_worker(path_camera, widget, get_ekf=None):
    """Background thread: encode and push frames to the widget."""

    while not _live_stop.is_set():
        with _frame_lock:
            frame = _latest_frame

        if frame is None:
            time.sleep(0.01)
            continue

        frame = frame.copy()

        # Draw global path
        if path_camera is not None:
            cv2.polylines(
                frame, [path_camera], False,
                (0, 255, 255), 3
            )

        # Draw Kalman uncertainties
        ekf = get_ekf() if get_ekf is not None else None

        if ekf is not None:
            draw_uncertainty_ellipse(frame, ekf)
            draw_uncertainty_cone(frame, ekf)

        # Resize after drawing all annotations
        frame = cv2.resize(
            frame, None, fx=0.5, fy=0.5
        )

        ok, buf = cv2.imencode(
            ".jpg", frame,
            [cv2.IMWRITE_JPEG_QUALITY, 70]
        )

        if ok:
            widget.value = buf.tobytes()

        time.sleep(1 / 15)


def start_live_camera_new(coords=None, get_ekf=None):
    global _live_thread, _display_thread

    path_camera = None

    if coords is not None and len(coords) >= 2:
        H_mm_inv = np.linalg.inv(H_mm)
        pts = np.float32(coords).reshape(-1, 1, 2)

        path_camera = np.rint(
            cv2.perspectiveTransform(pts, H_mm_inv)
        ).astype(np.int32)

    widget = widgets.Image(format="jpeg")
    display(widget)

    _live_stop.clear()

    _live_thread = threading.Thread(
        target=live_camera_worker,
        daemon=True
    )

    _display_thread = threading.Thread(
        target=display_worker,
        args=(path_camera, widget, get_ekf),
        daemon=True
    )

    _live_thread.start()
    _display_thread.start()