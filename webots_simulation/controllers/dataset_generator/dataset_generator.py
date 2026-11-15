"""Synthetic training data for the victim detector (Supervisor controller).

A nadir camera identical to the drones' camera (1280x720, 65.5 deg) is moved
to random positions, heights (8-22 m) and headings. For every shot 0-3 lying
victims are placed under it with random headings, some of them partly or
fully covered by debris. Because the simulator knows every pose, the YOLO
bounding boxes are computed exactly by projecting the body into the image,
so no image has to be labelled by hand.

Output (YOLO format) in datasets/webots_sar:
    images/{train,val,test}/*.jpg, labels/{train,val,test}/*.txt,
    kinds/{train,val,test}/*.txt (victim class of each label line, for evaluation),
    data.yaml, manifest.csv (what is in every image), preview/*.jpg
"""

import csv
import math
import random
from pathlib import Path

import cv2
import numpy as np
from controller import Supervisor

SHOTS = 2000
SEED = 2026
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
ALTITUDE_RANGE = (8.0, 22.0)          # m
AREA_HALF = 36.0                      # m, keeps the whole image inside the arena
MIN_SEPARATION = 2.5                  # m between victims in one shot
PREVIEW_COUNT = 30

OUT = Path(__file__).resolve().parents[3] / "datasets" / "webots_sar"

# Same victims, covers and lying pose as the mission world.
VICTIMS = [
    ("RESCUE_VICTIM_01", "FULL", None),
    ("RESCUE_VICTIM_02", "FULL", None),
    ("RESCUE_VICTIM_03", "PARTIAL_HEAD", "SAR_COVER_03"),
    ("RESCUE_VICTIM_04", "PARTIAL_LEGS", "SAR_COVER_04"),
    ("RESCUE_VICTIM_05", "HIDDEN", "SAR_COVER_05"),
    ("RESCUE_VICTIM_06", "HIDDEN", "SAR_COVER_06"),
]
COVER_OFFSET = {"SAR_COVER_03": 1.0, "SAR_COVER_04": 0.1, "SAR_COVER_05": 0.6, "SAR_COVER_06": 0.6}
LYING_Z = 0.2
COVER_Z = 0.6
PARKED = [500.0, 500.0, -50.0]        # unused victims and covers are moved out of sight

# Body extent in the Pedestrian's own frame (z runs from feet to head).
BODY_X = (-0.15, 0.15)
BODY_Y = (-0.32, 0.32)
# Visible part along z for each class; HIDDEN gets no label.
VISIBLE_Z = {
    "FULL": (-1.27, 0.55),
    "PARTIAL_HEAD": (-0.30, 0.55),     # torso and legs under the slab
    "PARTIAL_LEGS": (-1.27, -0.75),    # head and torso under the slab
}
MIN_BOX_PX = 8


def lying_rotation(heading):
    """Axis-angle rotation that lays a pedestrian model flat on the ground with the given heading."""
    c, s = math.cos(heading), math.sin(heading)
    angle = math.acos(max(-1.0, min(1.0, (c - 1.0) / 2.0)))
    norm = 2.0 * math.sin(angle)
    return [-s / norm, (c + 1.0) / norm, s / norm, angle]


def body_corners(x, y, heading, z_range):
    """World coordinates of the visible body box of a lying victim."""
    c, s = math.cos(heading), math.sin(heading)
    corners = []
    for bx in BODY_X:
        for by in BODY_Y:
            for bz in z_range:
                # Rotation Rz(heading) * Ry(pi/2): local (bx, by, bz) -> world
                wx = c * bz - s * by
                wy = s * bz + c * by
                wz = -bx
                corners.append((x + wx, y + wy, LYING_Z + wz))
    return corners


def project(point, cam, yaw, focal, width, height):
    """Pixel of a world point for a nadir camera; image up = heading direction."""
    dx, dy = point[0] - cam[0], point[1] - cam[1]
    depth = cam[2] - point[2]
    forward = math.cos(yaw) * dx + math.sin(yaw) * dy
    right = math.sin(yaw) * dx - math.cos(yaw) * dy
    return width / 2 + focal * right / depth, height / 2 - focal * forward / depth


def main():
    """Generate the synthetic training images: random scenes of lying people (some
    partially covered), a nadir image from a random altitude, and exact YOLO labels
    computed from the known positions.
    """
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())
    rng = random.Random(SEED)
    camera = robot.getDevice("camera")
    camera.enable(timestep)
    width, height = camera.getWidth(), camera.getHeight()
    focal = (width / 2) / math.tan(camera.getFov() / 2)

    me = robot.getSelf()
    cam_translation = me.getField("translation")
    cam_rotation = me.getField("rotation")
    nodes = []
    for def_name, kind, cover_def in VICTIMS:
        victim = robot.getFromDef(def_name)
        cover = robot.getFromDef(cover_def) if cover_def else None
        nodes.append((victim, kind, cover, cover_def))

    for split in SPLIT:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "kinds" / split).mkdir(parents=True, exist_ok=True)
    (OUT / "preview").mkdir(parents=True, exist_ok=True)
    manifest = (OUT / "manifest.csv").open("w", newline="", encoding="utf-8")
    writer = csv.writer(manifest)
    writer.writerow(["image", "split", "altitude_m", "yaw_deg", "victims", "kinds", "boxes"])

    order = list(range(SHOTS))
    rng.shuffle(order)
    n_train = int(SHOTS * SPLIT["train"])
    n_val = int(SHOTS * SPLIT["val"])
    split_of = {}
    for rank, shot in enumerate(order):
        split_of[shot] = "train" if rank < n_train else "val" if rank < n_train + n_val else "test"

    for shot in range(SHOTS):
        altitude = rng.uniform(*ALTITUDE_RANGE)
        yaw = rng.uniform(-math.pi, math.pi)
        cx = rng.uniform(-AREA_HALF, AREA_HALF)
        cy = rng.uniform(-AREA_HALF, AREA_HALF)
        across = 2 * altitude * math.tan(camera.getFov() / 2)
        along = across * height / width

        count = rng.choices([0, 1, 2, 3], weights=[15, 45, 25, 15])[0]
        chosen = rng.sample(range(len(nodes)), count)
        placed = []
        for i, (victim, kind, cover, cover_def) in enumerate(nodes):
            if i not in chosen:
                victim.getField("translation").setSFVec3f(PARKED)
                if cover:
                    cover.getField("translation").setSFVec3f(PARKED)
                continue
            for _ in range(100):
                # Position in the image frame (forward = image up, right = image
                # right), slightly beyond the border so some bodies are cut off.
                f = rng.uniform(-0.52, 0.52) * along
                r = rng.uniform(-0.52, 0.52) * across
                px = cx + f * math.cos(yaw) + r * math.sin(yaw)
                py = cy + f * math.sin(yaw) - r * math.cos(yaw)
                if all(math.hypot(px - qx, py - qy) >= MIN_SEPARATION for qx, qy, *_ in placed):
                    break
            heading = rng.uniform(-math.pi, math.pi)
            if abs(abs(heading) - math.pi) < 1e-3:
                heading = 0.0
            victim.getField("translation").setSFVec3f([px, py, LYING_Z])
            victim.getField("rotation").setSFRotation(lying_rotation(heading))
            if cover:
                d = COVER_OFFSET[cover_def]
                cover.getField("translation").setSFVec3f(
                    [px - d * math.cos(heading), py - d * math.sin(heading), COVER_Z])
                cover.getField("rotation").setSFRotation([0, 0, 1, heading])
            placed.append((px, py, heading, kind))

        cam_translation.setSFVec3f([cx, cy, altitude])
        cam_rotation.setSFRotation([0, 0, 1, yaw])
        for _ in range(3):            # let the new poses reach the renderer
            if robot.step(timestep) == -1:
                manifest.close()
                return

        image = np.frombuffer(camera.getImage(), np.uint8).reshape((height, width, 4))[:, :, :3].copy()
        labels, kinds, boxes, label_kinds = [], [], [], []
        for px, py, heading, kind in placed:
            kinds.append(kind)
            if kind not in VISIBLE_Z:
                continue
            pixels = [project(p, (cx, cy, altitude), yaw, focal, width, height)
                      for p in body_corners(px, py, heading, VISIBLE_Z[kind])]
            us, vs = [u for u, _ in pixels], [v for _, v in pixels]
            x1, x2 = max(0.0, min(us)), min(float(width), max(us))
            y1, y2 = max(0.0, min(vs)), min(float(height), max(vs))
            if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
                continue
            boxes.append((x1, y1, x2, y2))
            label_kinds.append(kind)
            labels.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                          f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")

        split = split_of[shot]
        name = f"shot_{shot:04d}"
        cv2.imwrite(str(OUT / "images" / split / f"{name}.jpg"), image,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(labels), encoding="utf-8")
        (OUT / "kinds" / split / f"{name}.txt").write_text("\n".join(label_kinds), encoding="utf-8")
        writer.writerow([name, split, round(altitude, 2), round(math.degrees(yaw), 1),
                         len(placed), ";".join(kinds), len(boxes)])

        if shot < PREVIEW_COUNT:
            preview = image.copy()
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(preview, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
            cv2.imwrite(str(OUT / "preview" / f"{name}.jpg"), preview)
        if shot % 50 == 0:
            print(f"[DATASET] {shot}/{SHOTS} images", flush=True)

    manifest.close()
    (OUT / "data.yaml").write_text(
        f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: person\n", encoding="utf-8")
    print(f"[DATASET] Done: {SHOTS} images in {OUT}", flush=True)
    robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)


if __name__ == "__main__":
    main()
