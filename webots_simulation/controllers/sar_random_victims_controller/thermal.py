"""Thermal camera of one drone (simulated).

Webots has no thermal sensor, so the thermal image is built from the
camera's recognition segmentation: the people (Pedestrian nodes, the only
objects with recognition colours in the world) are drawn where the camera
sees them and everything else stays black. Debris hides the body parts it
covers, as it blocks heat in reality, and the image does not depend on the
light, so it works at night as well. The mask is turned into a thermal-like
image: warm bodies on a cooler, noisy background, blurred by heat spread and
the optics. Warm blobs are found by thresholding, located on the ground with
the pinhole model of the nadir camera and sent to the rescue vehicle like the
RGB detections.
"""

import csv
import json
import math
import os

import cv2
import numpy as np

BACKGROUND_LEVEL = 80        # grey level of the ground (about ambient temperature)
BODY_LEVEL = 210             # grey level of skin and clothes (about 30-34 degC)
NOISE_LEVEL = 8.0            # standard deviation of the sensor noise (grey levels)
BLUR_SIZE = 9                # px, heat spread and optics
HOT_THRESHOLD = 150          # grey level that counts as a warm body
MIN_BLOB_AREA = 80           # px; smaller blobs are noise or a hand
FULL_BODY_AREA = 2000        # px of a whole lying body at 10 m (sets the confidence)
GROUND_HEIGHT = 0.25         # m, height of a lying body above the floor
SAME_PERSON_RADIUS = 3.0     # m; closer reports from this drone are the same person


class ThermalCamera:
    """Simulated thermal camera of one drone that reports warm bodies to the rescue vehicle."""
    def __init__(self, robot, timestep, drone_name, scenario, evidence_dir, inbox, log_file, seed):
        """Enable the camera with recognition segmentation and prepare the log and folders."""
        self.camera = robot.getDevice("thermal camera")
        self.drone = drone_name
        self.tag = drone_name.lower().replace(" ", "_")
        self.scenario = scenario
        if self.camera is None:
            print(f"[{drone_name}] WARNING: no 'thermal camera' device; thermal images are not taken",
                  flush=True)
            return
        self.camera.enable(128)
        self.camera.recognitionEnable(128)
        self.camera.enableRecognitionSegmentation()
        self.width, self.height = self.camera.getWidth(), self.camera.getHeight()
        self.focal = (self.width / 2) / math.tan(self.camera.getFov() / 2)
        self.evidence_dir = evidence_dir
        self.evidence_dir.mkdir(parents=True, exist_ok=True)
        self.inbox = inbox
        self.log_file = log_file
        with self.log_file.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(["time_s", "x_m", "y_m", "blob_area_px", "confidence", "alert_sent"])
        self.rng = np.random.default_rng(seed)
        self.reported = []
        self.sequence = 0

    def footprint(self, altitude):
        """Ground size (across, along) of the thermal image at this altitude (m)."""
        depth = altitude - GROUND_HEIGHT
        return self.width * depth / self.focal, self.height * depth / self.focal

    def to_ground(self, u, v, x, y, altitude, yaw):
        """World (x, y) of image pixel (u, v); same mounting as the RGB camera (perception.py)."""
        depth = altitude - GROUND_HEIGHT
        forward = (self.height / 2 - v) * depth / self.focal
        right = (u - self.width / 2) * depth / self.focal
        return (x + forward * math.cos(yaw) + right * math.sin(yaw),
                y + forward * math.sin(yaw) - right * math.cos(yaw))

    def image(self):
        """Thermal-like grey image (uint8) from the segmentation of the people in view."""
        raw = self.camera.getRecognitionSegmentationImage()
        if not raw:
            return None
        seg = np.frombuffer(raw, np.uint8).reshape((self.height, self.width, 4))[:, :, :3]
        body = seg.max(axis=2) > 0
        picture = np.full((self.height, self.width), BACKGROUND_LEVEL, np.float32)
        picture[body] = BODY_LEVEL
        picture = cv2.GaussianBlur(picture, (BLUR_SIZE, BLUR_SIZE), 0)
        picture += self.rng.normal(0.0, NOISE_LEVEL, picture.shape).astype(np.float32)
        return np.clip(picture, 0, 255).astype(np.uint8)

    def process(self, now, x, y, altitude, yaw):
        """Analyse one thermal frame; returns the number of warm blobs found."""
        if self.camera is None:
            return 0
        picture = self.image()
        if picture is None:
            return 0
        hot = (cv2.GaussianBlur(picture, (5, 5), 0) > HOT_THRESHOLD).astype(np.uint8)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(hot)
        blobs = [(stats[i], centroids[i]) for i in range(1, count)
                 if stats[i][cv2.CC_STAT_AREA] >= MIN_BLOB_AREA]

        new = []
        for stat, (u, v) in blobs:
            gx, gy = self.to_ground(u, v, x, y, altitude, yaw)
            area = int(stat[cv2.CC_STAT_AREA])
            confidence = round(min(1.0, area / FULL_BODY_AREA), 3)
            is_new = not any(math.hypot(gx - px, gy - py) < SAME_PERSON_RADIUS for px, py in self.reported)
            with self.log_file.open("a", newline="", encoding="utf-8") as file:
                csv.writer(file).writerow([round(now, 2), round(gx, 2), round(gy, 2), area, confidence, int(is_new)])
            if is_new:
                self.reported.append((gx, gy))
                new.append((gx, gy, confidence, stat))

        if new:
            evidence = self.evidence_dir / f"{self.tag}_thermal_{int(now * 1000):09d}.jpg"
            colour = cv2.applyColorMap(picture, cv2.COLORMAP_INFERNO)
            for _, _, confidence, stat in new:
                left, top, w, h = (int(v) for v in stat[:4])
                cv2.rectangle(colour, (left - 4, top - 4), (left + w + 4, top + h + 4), (255, 255, 255), 2)
                cv2.putText(colour, f"warm body {confidence:.2f}", (left, max(14, top - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.imwrite(str(evidence), colour)
            for gx, gy, confidence, _ in new:
                self.send_alert(now, gx, gy, confidence, evidence)
        return len(blobs)

    def send_alert(self, now, gx, gy, confidence, evidence):
        """Write one unverified "warm body" alert to the rescue vehicle's inbox."""
        self.sequence += 1
        event_id = f"{self.scenario}_{self.tag}_thermal_{self.sequence:03d}_{int(now * 1000)}"
        packet = {
            "kind": "SAR_POSSIBLE_PERSON_V1",
            "event_id": event_id,
            "scenario": self.scenario,
            "drone": self.drone,
            "simulation_time_s": round(now, 2),
            "estimated_x_m": round(gx, 2),
            "estimated_y_m": round(gy, 2),
            "confidence": confidence,
            "status": "UNVERIFIED_WARM_BODY",
            "source": "THERMAL_BLOB",
            "coordinate_system": "LOCAL_WEBOTS_XY_METERS",
            "evidence_image": str(evidence),
        }
        path = self.inbox / f"alert_{self.tag}_thermal_{self.sequence:03d}.json"
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(packet), encoding="utf-8")
        os.replace(temp, path)
        print(f"[{self.drone}] WARM BODY at ({gx:.1f}, {gy:.1f}), blob confidence {confidence:.2f} "
              f"-> alert sent to rescue vehicle", flush=True)
