"""Run setup (Supervisor): victim placement and per-run configuration.

At every Webots start or reset the six victims are placed uniformly at random
inside the search area, lying on the ground with a random heading. Debris
covers are moved onto the PARTIAL and HIDDEN victims, and each victim's phone
(sar_victim_phone) is placed on its body. The ground truth is
written for evaluation only; the drones and the rescue dispatch never read it.

The same seed also sets the simulated starting charge of each drone (one of
them starts low), written to runtime/run_config.json, so a whole run can be
repeated with SAR_VICTIM_SEED.

With SAR_NIGHT=1 the light and the sky are turned down to almost nothing, so
the RGB camera sees very little; the thermal camera and the phone receiver
are not affected.

For unattended experiments (run_experiments.py) set SAR_BATCH=1: the
supervisor then closes Webots once every drone has finished its mission (after
FINAL_WAIT seconds, so the vehicle can locate the last phones), or after
SAR_MAX_TIME simulated seconds (default 1800).
"""

import json
import math
import os
import random
import secrets
import time
from pathlib import Path

from controller import Supervisor

SCENARIO = "sar_vehicle_random_victims"

# (victim DEF, visibility class, visible part, cover DEF)
VICTIMS = [
    ("RESCUE_VICTIM_01", "FULL", "whole_body", None),
    ("RESCUE_VICTIM_02", "FULL", "whole_body", None),
    ("RESCUE_VICTIM_03", "PARTIAL", "head_and_shoulders", "SAR_COVER_03"),
    ("RESCUE_VICTIM_04", "PARTIAL", "legs", "SAR_COVER_04"),
    ("RESCUE_VICTIM_05", "HIDDEN", "none", "SAR_COVER_05"),
    ("RESCUE_VICTIM_06", "HIDDEN", "none", "SAR_COVER_06"),
]

# Lying Pedestrian: the PROTO origin sits near the upper chest, the body
# extends about 1.6 m from there towards the feet.
LYING_Z = 0.2
BODY_CENTER_OFFSET = 0.6   # m from the origin towards the feet

# Cover centre measured from the victim origin towards the feet (m).
# Box sizes are defined in the world file.
COVER_OFFSET = {
    "SAR_COVER_03": 1.0,    # 1.4 m slab over torso and legs, head stays visible
    "SAR_COVER_04": 0.1,    # 1.3 m slab over head and torso, legs stay visible
    "SAR_COVER_05": 0.6,    # 2.6 m slab over the whole body
    "SAR_COVER_06": 0.6,
}
COVER_Z = 0.6

PHONE_Z = 0.2       # m, the phone lies with the body
FINAL_WAIT = 30.0   # s after the last landing before Webots is closed (batch mode)

WALL_MARGIN = 3.0
MIN_SEPARATION = 5.0
DRONE_NAMES = ["SAR Drone 1", "SAR Drone 2", "SAR Drone 3"]
# Simulated starting charge (%). One randomly chosen drone starts low, so the
# return, landing, battery swap and task handover happen early in every run.
LOW_START_RANGE = (25.0, 30.0)
NORMAL_START_RANGE = (75.0, 100.0)

KEEP_OUT = [                      # (centre, radius): vehicle and landing pads
    ((0.0, -0.4), 5.0),
    ((-4.5, -5.4), 3.5),
    ((0.0, -5.4), 3.5),
    ((4.5, -5.4), 3.5),
]


def arena_half_size(robot):
    """Half the width and length (m) of the search area, read from the world file."""
    children = robot.getRoot().getField("children")
    for i in range(children.getCount()):
        node = children.getMFNode(i)
        if node.getTypeName() == "RectangleArena":
            size_x, size_y = node.getField("floorSize").getSFVec2f()
            return size_x / 2.0, size_y / 2.0
    raise RuntimeError("RectangleArena not found in the world")


def choose_positions(rng, half_x, half_y, count):
    """Uniform random points in the search area, away from walls, base and each other."""
    for _ in range(5000):
        placed = []
        for _ in range(200):
            x = rng.uniform(-half_x + WALL_MARGIN, half_x - WALL_MARGIN)
            y = rng.uniform(-half_y + WALL_MARGIN, half_y - WALL_MARGIN)
            if any(math.hypot(x - cx, y - cy) < r for (cx, cy), r in KEEP_OUT):
                continue
            if any(math.hypot(x - px, y - py) < MIN_SEPARATION for px, py in placed):
                continue
            placed.append((x, y))
            if len(placed) == count:
                return placed
    raise RuntimeError("Could not place the victims; search area too small")


def lying_rotation(heading):
    """Axis-angle for a body lying flat with its head pointing towards `heading`.

    Rotation = Rz(heading) * Ry(pi/2): the PROTO's up axis becomes horizontal.
    """
    c, s = math.cos(heading), math.sin(heading)
    angle = math.acos(max(-1.0, min(1.0, (c - 1.0) / 2.0)))
    norm = 2.0 * math.sin(angle)
    return [-s / norm, (c + 1.0) / norm, s / norm, angle]


def make_night(robot):
    """Turn the world's light and sky down to a moonless night."""
    children = robot.getRoot().getField("children")
    for i in range(children.getCount()):
        node = children.getMFNode(i)
        if node.getTypeName() in ("TexturedBackgroundLight", "TexturedBackground"):
            node.getField("luminosity").setSFFloat(0.02)


def mission_finished(swarm_folder, now):
    """True when every drone reports DONE (a drone silent for 20 s has stopped, e.g. crashed)."""
    statuses = []
    for path in swarm_folder.glob("status_*.json"):
        try:
            statuses.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            return False
    if len(statuses) < len(DRONE_NAMES):
        return False
    return all(s.get("state") == "DONE" or now - s.get("time", now) > 20.0 for s in statuses)


def main():
    """Prepare one run: choose the seed, the low-battery drone and the starting charges,
    place the victims, debris and phones at random, and save the ground truth
    for the evaluation only (it is never sent to the drones).
    """
    robot = Supervisor()
    timestep = int(robot.getBasicTimeStep())

    provided_seed = os.environ.get("SAR_VICTIM_SEED")
    seed = int(provided_seed) if provided_seed is not None else secrets.randbits(32)
    rng = random.Random(seed)

    # Written before the first step so the drones can start with it.
    battery_rng = random.Random(seed + 1)
    low_drone = battery_rng.choice(DRONE_NAMES)
    battery_start = {name: round(battery_rng.uniform(*(LOW_START_RANGE if name == low_drone
                                                       else NORMAL_START_RANGE)), 1)
                     for name in DRONE_NAMES}
    runtime = Path(__file__).resolve().parents[2] / "runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    config_file = runtime / "run_config.json"
    temp = config_file.with_suffix(".tmp")
    run_id = f"run_{seed}_{int(time.time())}"
    temp.write_text(json.dumps({
        "run_id": run_id,
        "seed": seed,
        "created": time.time(),
        "battery_start": battery_start,
    }, indent=2), encoding="utf-8")
    os.replace(temp, config_file)

    night = os.environ.get("SAR_NIGHT") == "1"
    if night:
        make_night(robot)
    half_x, half_y = arena_half_size(robot)
    positions = choose_positions(rng, half_x, half_y, len(VICTIMS))

    truth = []
    for (def_name, visibility, visible_part, cover_def), (x, y) in zip(VICTIMS, positions):
        heading = rng.uniform(-math.pi, math.pi)
        if abs(abs(heading) - math.pi) < 1e-3:   # avoid the axis-angle singularity
            heading = 0.0
        to_feet = (-math.cos(heading), -math.sin(heading))

        victim = robot.getFromDef(def_name)
        if victim is None:
            raise RuntimeError(f"Victim {def_name} missing from the world")
        victim.getField("translation").setSFVec3f([x, y, LYING_Z])
        victim.getField("rotation").setSFRotation(lying_rotation(heading))

        if cover_def is not None:
            cover = robot.getFromDef(cover_def)
            if cover is None:
                raise RuntimeError(f"Cover {cover_def} missing from the world")
            offset = COVER_OFFSET[cover_def]
            cover.getField("translation").setSFVec3f(
                [x + offset * to_feet[0], y + offset * to_feet[1], COVER_Z])
            cover.getField("rotation").setSFRotation([0, 0, 1, heading])

        center_x = x + BODY_CENTER_OFFSET * to_feet[0]
        center_y = y + BODY_CENTER_OFFSET * to_feet[1]
        phone = robot.getFromDef(def_name.replace("RESCUE_VICTIM", "SAR_PHONE"))
        if phone is None:
            raise RuntimeError(f"Phone of {def_name} missing from the world")
        phone.getField("translation").setSFVec3f([center_x, center_y, PHONE_Z])
        truth.append({
            "victim": victim.getField("name").getSFString(),
            "visibility": visibility,
            "visible_part": visible_part,
            "x_m": round(center_x, 3),
            "y_m": round(center_y, 3),
            "heading_deg": round(math.degrees(heading), 1),
        })

    # One step makes the new poses visible to the other controllers.
    if robot.step(timestep) == -1:
        return

    folder = Path(__file__).resolve().parents[2] / "results" / "mission_logs" / SCENARIO
    folder.mkdir(parents=True, exist_ok=True)
    truth_file = folder / "victim_ground_truth_EVALUATION_ONLY.json"
    truth_file.write_text(json.dumps({
        "scenario": SCENARIO,
        "purpose": "EVALUATION_ONLY; never read by the drones or the rescue dispatch",
        "random_seed": seed,
        "night": night,
        "placement": "uniform over the search area, lying pose, random heading",
        "search_area_m": [2 * half_x, 2 * half_y],
        "battery_start_percent": battery_start,
        "victims": truth,
    }, indent=2), encoding="utf-8")

    print(f"[SAR RANDOM VICTIMS] Placed 6 lying victims (2 FULL, 2 PARTIAL, 2 HIDDEN); "
          f"seed={seed}{'; NIGHT' if night else ''}", flush=True)
    print(f"[SAR RANDOM VICTIMS] Ground truth EVALUATION ONLY: {truth_file}", flush=True)

    batch = os.environ.get("SAR_BATCH") == "1"
    max_time = float(os.environ.get("SAR_MAX_TIME", "1800"))
    swarm_folder = runtime / "swarm" / run_id
    next_check = 0.0
    finished_at = None
    while robot.step(timestep) != -1:
        if not batch:
            continue
        now = robot.getTime()
        if now < next_check:
            continue
        next_check = now + 1.0
        if now > max_time:
            print(f"[SAR RANDOM VICTIMS] Time limit {max_time:.0f} s reached; closing Webots", flush=True)
            robot.simulationQuit(1)
        elif finished_at is None and mission_finished(swarm_folder, now):
            finished_at = now
            print(f"[SAR RANDOM VICTIMS] All drones finished; closing Webots in {FINAL_WAIT:.0f} s",
                  flush=True)
        elif finished_at is not None and now - finished_at >= FINAL_WAIT:
            robot.simulationQuit(0)


if __name__ == "__main__":
    main()
