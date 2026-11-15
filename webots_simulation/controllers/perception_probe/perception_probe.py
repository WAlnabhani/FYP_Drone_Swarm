"""Perception probe: can YOLOv8 see the Webots victims from the drone camera?

Calibration experiment only, separate from the search mission. The drone is
flown directly above victims listed in the evaluation ground-truth file (the
mission controller never reads this file). For every (victim, altitude) pair
the raw camera frame, the YOLO result and one CSV row are saved.
"""

import csv
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from controller import Robot
from ultralytics import YOLO

# Flight constants for the Mavic 2 Pro (Webots mavic2pro_patrol example)
K_VERTICAL_THRUST = 68.5
K_VERTICAL_OFFSET = 0.6
K_VERTICAL_P = 3.0
K_ROLL_P = 50.0
K_PITCH_P = 30.0

# Position hold gains (tuned for this probe; disturbance units as in the example)
HOLD_KP = 0.5      # per metre of position error
HOLD_KD = 1.0      # per m/s of velocity
HOLD_MAX = 1.0

ROOT = Path(__file__).resolve().parents[2]
TRUTH_FILE = (ROOT / "results" / "mission_logs" / "sar_vehicle_random_victims"
              / "victim_ground_truth_EVALUATION_ONLY.json")
PROBE_ROOT = ROOT / "results" / "perception_probe"
MODEL_PATH = ROOT.parent / "yolov8m.pt"
# The nadir camera sees a lying person at any angle, so every frame is
# also checked rotated by 90, 180 and 270 degrees (test-time augmentation).
ROTATIONS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180,
             270: cv2.ROTATE_90_COUNTERCLOCKWISE}

# (visibility class, which victim of that class, altitudes to test in metres)
PLAN = [
    ("FULL", 0, [10, 15, 20]),
    ("FULL", 1, [15, 20]),
    ("PARTIAL", 0, [15]),
    ("PARTIAL", 1, [15]),
    ("HIDDEN", 0, [15]),
]
POSITION_TOLERANCE = 0.6   # m
SPEED_TOLERANCE = 0.3      # m/s
ALTITUDE_TOLERANCE = 0.3   # m
SETTLE_TIME = 3.0          # s of stable hover before taking the picture
YOLO_CONF = 0.10           # low on purpose, to also see weak detections


def clamp(value, low, high):
    """Limit a value to the range [low, high]."""
    return max(low, min(value, high))


class PerceptionProbe:
    """Test drone that checks the pretrained YOLOv8 model on Webots victims at several altitudes."""
    def __init__(self):
        """Set up the sensors, motors, camera and the pretrained detector."""
        self.robot = Robot()
        self.timestep = int(self.robot.getBasicTimeStep())

        self.imu = self.robot.getDevice("inertial unit")
        self.gps = self.robot.getDevice("gps")
        self.gyro = self.robot.getDevice("gyro")
        self.camera = self.robot.getDevice("camera")
        for sensor in (self.imu, self.gps, self.gyro, self.camera):
            sensor.enable(self.timestep)
        self.robot.getDevice("camera pitch").setPosition(1.57)  # look straight down

        names = ["front left propeller", "front right propeller",
                 "rear left propeller", "rear right propeller"]
        self.motors = [self.robot.getDevice(name) for name in names]
        for motor in self.motors:
            motor.setPosition(float("inf"))
            motor.setVelocity(1.0)

        self.target_altitude = 5.0
        self.tasks = []
        self.model = YOLO(str(MODEL_PATH))

        # One results folder per probe world, so runs do not overwrite each other
        self.out_dir = PROBE_ROOT / Path(self.robot.getWorldPath()).stem
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.out_dir / "probe_results.csv"
        with self.csv_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([
                "victim", "visibility", "target_altitude_m", "altitude_m",
                "horizontal_offset_m", "image_size", "boxes", "max_confidence", "best_rotation_deg", "inference_ms_4_rotations",
                "largest_box_px", "raw_image", "annotated_image",
            ])

    def load_truth(self, start_wall_time):
        """Read the file only once the supervisor has written it for this run."""
        try:
            if TRUTH_FILE.stat().st_mtime < start_wall_time - 2.0:
                return None
            return json.loads(TRUTH_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def build_tasks(self, truth):
        """Build the list of (victim, altitude) pairs to test from the test plan."""
        groups = {}
        for victim in truth["victims"]:
            groups.setdefault(victim["visibility"], []).append(victim)
        for visibility, index, altitudes in PLAN:
            group = groups.get(visibility, [])
            if index < len(group):
                for altitude in altitudes:
                    self.tasks.append((group[index], altitude))

    def hold_position(self, x, y, yaw, tx, ty, vx, vy):
        """Fly to (tx, ty) without turning, using roll and pitch only.

        A PD law on the position error, expressed in the drone's body frame.
        Keeping the heading fixed avoids the circling seen with heading-based
        steering and keeps the camera image orientation constant.
        """
        ex, ey = tx - x, ty - y
        forward_err = math.cos(yaw) * ex + math.sin(yaw) * ey
        left_err = -math.sin(yaw) * ex + math.cos(yaw) * ey
        forward_vel = math.cos(yaw) * vx + math.sin(yaw) * vy
        left_vel = -math.sin(yaw) * vx + math.cos(yaw) * vy

        pitch_d = -clamp(HOLD_KP * forward_err - HOLD_KD * forward_vel, -HOLD_MAX, HOLD_MAX)
        roll_d = clamp(HOLD_KP * left_err - HOLD_KD * left_vel, -HOLD_MAX, HOLD_MAX)
        return roll_d, pitch_d, math.hypot(ex, ey)

    def set_motors(self, roll, pitch, altitude, roll_rate, pitch_rate, roll_d, pitch_d):
        """Attitude and altitude control (from the Webots Mavic 2 Pro example)."""
        roll_input = K_ROLL_P * clamp(roll, -1, 1) + roll_rate + roll_d
        pitch_input = K_PITCH_P * clamp(pitch, -1, 1) + pitch_rate + pitch_d
        yaw_input = 0.0

        dz = clamp(self.target_altitude - altitude + K_VERTICAL_OFFSET, -1, 1)
        vertical_input = K_VERTICAL_P * dz ** 3

        base = K_VERTICAL_THRUST + vertical_input
        self.motors[0].setVelocity(base - yaw_input + pitch_input - roll_input)
        self.motors[1].setVelocity(-(base + yaw_input + pitch_input + roll_input))
        self.motors[2].setVelocity(-(base + yaw_input - pitch_input - roll_input))
        self.motors[3].setVelocity(base - yaw_input - pitch_input + roll_input)

    def capture(self, victim, target_altitude, x, y, altitude):
        """Run the detector on the current frame in four rotations and log the best result."""
        width, height = self.camera.getWidth(), self.camera.getHeight()
        frame = np.frombuffer(self.camera.getImage(), np.uint8)
        frame = frame.reshape((height, width, 4))[:, :, :3].copy()

        start = time.perf_counter()
        best = (-1.0, 0, None)   # (confidence, rotation, result)
        for angle, code in ROTATIONS.items():
            view = frame if code is None else cv2.rotate(frame, code)
            result = self.model.predict(view, classes=[0], conf=YOLO_CONF,
                                        imgsz=640, device="cpu", verbose=False)[0]
            conf = max((float(box.conf[0]) for box in result.boxes), default=0.0)
            if conf > best[0]:
                best = (conf, angle, result)
        max_conf, best_angle, result = best
        inference_ms = (time.perf_counter() - start) * 1000.0
        boxes = len(result.boxes)
        largest = 0
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            largest = max(largest, int(max(x2 - x1, y2 - y1)))

        tag = (f"{victim['victim'].lower().replace(' ', '_')}_"
               f"{victim['visibility'].lower()}_alt{int(target_altitude):02d}")
        raw_file = self.out_dir / f"{tag}_raw.jpg"
        annotated_file = self.out_dir / f"{tag}_yolo.jpg"
        cv2.imwrite(str(raw_file), frame)
        cv2.imwrite(str(annotated_file), result.plot())

        offset = math.hypot(victim["x_m"] - x, victim["y_m"] - y)
        with self.csv_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([
                victim["victim"], victim["visibility"], target_altitude,
                round(altitude, 2), round(offset, 2), f"{width}x{height}",
                boxes, round(max_conf, 3), best_angle, round(inference_ms), largest,
                raw_file.name, annotated_file.name,
            ])
        print(f"[PROBE] {victim['victim']} ({victim['visibility']}) at "
              f"{altitude:.1f} m: {boxes} box(es), max conf {max_conf:.2f} (rotation {best_angle}), "
              f"largest box {largest} px, YOLO {inference_ms:.0f} ms",
              flush=True)

    def run(self):
        """Fly over each test victim at each altitude and record the detection results."""
        start_wall_time = time.time()
        truth = None
        task_index = 0
        settle_start = None
        last_xy = None
        dt = self.timestep / 1000.0
        print("[PROBE] Waiting for victim placement...", flush=True)

        while self.robot.step(self.timestep) != -1:
            roll, pitch, yaw = self.imu.getRollPitchYaw()
            x, y, altitude = self.gps.getValues()
            roll_rate, pitch_rate, _ = self.gyro.getValues()
            vx, vy = (0.0, 0.0) if last_xy is None else ((x - last_xy[0]) / dt, (y - last_xy[1]) / dt)
            last_xy = (x, y)
            roll_d = pitch_d = 0.0

            if truth is None:
                truth = self.load_truth(start_wall_time)
                if truth is not None:
                    self.build_tasks(truth)
                    print(f"[PROBE] {len(self.tasks)} measurements planned.", flush=True)

            elif task_index < len(self.tasks):
                victim, target_altitude = self.tasks[task_index]
                self.target_altitude = float(target_altitude)
                if altitude > 3.0:
                    roll_d, pitch_d, distance = self.hold_position(
                        x, y, yaw, victim["x_m"], victim["y_m"], vx, vy)
                    ready = (distance < POSITION_TOLERANCE
                             and math.hypot(vx, vy) < SPEED_TOLERANCE
                             and abs(altitude - target_altitude) < ALTITUDE_TOLERANCE)
                    now = self.robot.getTime()
                    if not ready:
                        settle_start = None
                    elif settle_start is None:
                        settle_start = now
                    elif now - settle_start >= SETTLE_TIME:
                        self.capture(victim, target_altitude, x, y, altitude)
                        task_index += 1
                        settle_start = None
                        if task_index == len(self.tasks):
                            print(f"[PROBE] Done. Results in {self.out_dir}", flush=True)

            self.set_motors(roll, pitch, altitude, roll_rate, pitch_rate, roll_d, pitch_d)


PerceptionProbe().run()
