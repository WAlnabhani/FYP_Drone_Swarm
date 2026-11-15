"""Victim detection and ground localisation for one drone.

Every analysed camera frame goes through the YOLOv8s model fine-tuned on
Webots images. Each detected box is projected to the ground with the pinhole
model of the nadir camera (image up = drone forward, image right = drone
right, as measured in the perception probe) and sent at once to the rescue
dispatch as an unverified alert. The ground truth is never used here.
"""

import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT.parent / "models" / "sar_yolov8s_webots.pt"
CONFIDENCE = 0.40          # chosen on the test split (highest F1)
IMAGE_SIZE = 1280
GROUND_HEIGHT = 0.25       # m, height of a lying body above the floor
SAME_PERSON_RADIUS = 3.0   # m; closer reports from this drone are treated as the same person


class Detector:
    """RGB victim detector of one drone (fine-tuned YOLOv8s + ground localisation)."""
    def __init__(self, camera, drone_name, scenario, evidence_dir):
        """Load the fine-tuned model and prepare the camera geometry and output folders."""
        from ultralytics import YOLO

        self.camera = camera
        self.drone = drone_name
        self.scenario = scenario
        self.model = YOLO(str(MODEL_PATH))
        self.width, self.height = camera.getWidth(), camera.getHeight()
        self.focal = (self.width / 2) / math.tan(camera.getFov() / 2)
        self.inbox = ROOT / "runtime" / "rescue_dispatch" / scenario
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.evidence_dir = Path(evidence_dir)
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.reported = []
        self.sequence = 0

    def to_ground(self, u, v, x, y, altitude, yaw):
        """World (x, y) of image pixel (u, v) for a nadir camera at (x, y, altitude)."""
        depth = altitude - GROUND_HEIGHT
        forward = (self.height / 2 - v) * depth / self.focal
        right = (u - self.width / 2) * depth / self.focal
        return (x + forward * math.cos(yaw) + right * math.sin(yaw),
                y + forward * math.sin(yaw) - right * math.cos(yaw))

    def process(self, now, x, y, altitude, yaw):
        """Analyse the current frame; returns (number of boxes, alerts sent, inference ms)."""
        raw = self.camera.getImage()
        frame = np.frombuffer(raw, np.uint8).reshape((self.height, self.width, 4))[:, :, :3].copy()

        start = time.perf_counter()
        result = self.model.predict(frame, conf=CONFIDENCE, imgsz=IMAGE_SIZE,
                                    device="cpu", verbose=False)[0]
        inference_ms = (time.perf_counter() - start) * 1000.0

        alerts = []
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            gx, gy = self.to_ground((x1 + x2) / 2, (y1 + y2) / 2, x, y, altitude, yaw)
            if any(math.hypot(gx - px, gy - py) < SAME_PERSON_RADIUS for px, py in self.reported):
                continue
            self.reported.append((gx, gy))
            alerts.append((gx, gy, float(box.conf[0])))

        if alerts:
            evidence = self.evidence_dir / f"{self.drone.lower().replace(' ', '_')}_{int(now * 1000):09d}.jpg"
            cv2.imwrite(str(evidence), result.plot())
            for gx, gy, confidence in alerts:
                self.send_alert(now, gx, gy, confidence, evidence)
        return len(result.boxes), len(alerts), inference_ms

    def send_alert(self, now, gx, gy, confidence, evidence):
        """Write one unverified "possible person" alert to the rescue vehicle's inbox."""
        self.sequence += 1
        tag = self.drone.lower().replace(" ", "_")
        event_id = f"{self.scenario}_{tag}_{self.sequence:03d}_{int(now * 1000)}"
        packet = {
            "kind": "SAR_POSSIBLE_PERSON_V1",
            "event_id": event_id,
            "scenario": self.scenario,
            "drone": self.drone,
            "simulation_time_s": round(now, 2),
            "estimated_x_m": round(gx, 2),
            "estimated_y_m": round(gy, 2),
            "confidence": round(confidence, 3),
            "status": "UNVERIFIED_POSSIBLE_PERSON",
            "source": "RGB_YOLOV8S_FINETUNED",
            "coordinate_system": "LOCAL_WEBOTS_XY_METERS",
            "evidence_image": str(evidence),
        }
        path = self.inbox / f"alert_{tag}_{self.sequence:03d}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(packet), encoding="utf-8")
        os.replace(temp, path)
        print(f"[{self.drone}] PERSON DETECTED at ({gx:.1f}, {gy:.1f}), "
              f"confidence {confidence:.2f} -> alert sent to rescue vehicle", flush=True)
