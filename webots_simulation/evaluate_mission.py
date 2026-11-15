"""Evaluate the last mission run from the logs of the three drones.

Coverage is the share of the search area that appeared in at least one
analysed camera frame (union of the logged image footprints). A victim counts
as "observed" if its body centre was inside at least one footprint; this is
the upper bound for what the detector could find. Alerts received by the
rescue vehicle are matched one-to-one to the true victims within 3 m to count
correct and false alerts and the localisation error, per sensor (RGB camera
or phone signal). Each phone position estimated by the vehicle is also compared
with its owner's true position. Swarm figures (handovers,
battery swaps, lanes completed and left over) come from the event logs.

Usage:  venv\\Scripts\\python webots_simulation\\evaluate_mission.py
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "results" / "mission_logs" / "sar_vehicle_random_victims"
RUNTIME = ROOT / "runtime"
AREA_HALF = 50.0
CELL = 0.5
MATCH_RADIUS = 3.0
DRONES = ["sar_drone_1", "sar_drone_2", "sar_drone_3"]


def read_csv(path):
    """Read a CSV log file into a list of dictionaries."""
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def inside_footprint(px, py, frame):
    """True for points (arrays) inside the rotated image rectangle of one frame."""
    x, y, yaw = float(frame["x_m"]), float(frame["y_m"]), float(frame["yaw_rad"])
    across, along = float(frame["footprint_across_m"]), float(frame["footprint_along_m"])
    dx, dy = px - x, py - y
    forward = dx * math.cos(yaw) + dy * math.sin(yaw)
    lateral = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return (np.abs(forward) <= along / 2) & (np.abs(lateral) <= across / 2)


def main():
    """Compare the mission logs with the ground truth and print all evaluation metrics.

    Computes coverage, swarm events, separation between drones, alert precision,
    localisation error, time to the first correct alert, thermal and phone
    results, and which victims were seen and found.
    """
    centres = np.arange(-AREA_HALF + CELL / 2, AREA_HALF, CELL)
    gx, gy = np.meshgrid(centres, centres)
    seen = np.zeros(gx.shape, dtype=bool)

    truth = json.loads((LOG_DIR / "victim_ground_truth_EVALUATION_ONLY.json").read_text(encoding="utf-8"))
    victims = truth["victims"]
    observed = {v["victim"]: [] for v in victims}

    print(f"Seed {truth['random_seed']}{' (night)' if truth.get('night') else ''}")
    for drone in DRONES:
        frames = read_csv(LOG_DIR / f"{drone}_frames.csv")
        events = read_csv(LOG_DIR / f"{drone}_events.csv")
        flight = read_csv(LOG_DIR / f"{drone}_flight.csv")
        for frame in frames:
            seen |= inside_footprint(gx, gy, frame)
            for v in victims:
                if inside_footprint(np.array(v["x_m"]), np.array(v["y_m"]), frame):
                    observed[v["victim"]].append((drone, float(frame["time_s"])))

        path = sum(math.hypot(float(b["x_m"]) - float(a["x_m"]), float(b["y_m"]) - float(a["y_m"]))
                   for a, b in zip(flight, flight[1:]))
        landed = [e for e in events if e["event"] == "LANDED"]
        end = f"landed at {landed[0]['time_s']} s" if landed else "not landed"
        print(f"{drone}: {len(frames)} frames, path {path:.0f} m, {end}")

    counts = {}
    for drone in DRONES:
        for e in read_csv(LOG_DIR / f"{drone}_events.csv"):
            counts[e["event"]] = counts.get(e["event"], 0) + 1
    config = json.loads((RUNTIME / "run_config.json").read_text(encoding="utf-8"))
    leftover = 0
    for path in (RUNTIME / "swarm" / config["run_id"]).glob("status_*.json"):
        leftover += json.loads(path.read_text(encoding="utf-8"))["pending"]

    print("\nSwarm:")
    for key in ["TASK_COMPLETED", "LOW_BATTERY", "TASKS_TRANSFERRED", "TASKS_ACCEPTED",
                "TASKS_KEPT", "BATTERY_SWAPPED_SIMULATED", "TASKS_DONATED", "WORK_REQUESTED"]:
        print(f"  {key}: {counts.get(key, 0)}")
    print(f"  Lanes still pending at the end: {leftover}")

    # Smallest 3-D distance between any two airborne drones (1 Hz flight logs)
    tracks = {}
    for drone in DRONES:
        for row in read_csv(LOG_DIR / f"{drone}_flight.csv"):
            if row["state"] in ("TAKEOFF", "WORK", "WAIT_WORK", "RETURN", "LAND") and float(row["altitude_m"]) > 0.5:
                tracks.setdefault(round(float(row["time_s"])), {})[drone] = (
                    float(row["x_m"]), float(row["y_m"]), float(row["altitude_m"]))
    closest = (float("inf"), None, None)
    for t, positions in tracks.items():
        names = sorted(positions)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                d = math.dist(positions[a], positions[b])
                if d < closest[0]:
                    closest = (d, t, f"{a} / {b}")
    if closest[1] is not None:
        print(f"  Smallest distance between two flying drones: {closest[0]:.1f} m "
              f"(at {closest[1]} s, {closest[2]})")
    print(f"  Collision-avoidance manoeuvres: {counts.get('COLLISION_AVOIDANCE', 0)}, "
          f"holds before the vehicle: {counts.get('HOLDING', 0)}, "
          f"crashes: {counts.get('CRASHED', 0)}")

    print(f"\nCoverage: {100.0 * seen.mean():.1f} % of {2 * AREA_HALF:.0f} x {2 * AREA_HALF:.0f} m")
    alerts = read_csv(LOG_DIR / "rescue_team_alerts.csv")
    pairs = sorted((math.hypot(float(a["estimated_x_m"]) - v["x_m"],
                               float(a["estimated_y_m"]) - v["y_m"]), i, j)
                   for i, a in enumerate(alerts) for j, v in enumerate(victims))
    used_alerts, used_victims, matches = set(), set(), {}
    for distance, i, j in pairs:
        if distance > MATCH_RADIUS:
            break
        if i in used_alerts or j in used_victims:
            continue
        used_alerts.add(i)
        used_victims.add(j)
        matches[j] = (alerts[i], distance)

    true_alerts = len(matches)
    false_alerts = len(alerts) - true_alerts
    print(f"\nAlerts at the rescue vehicle: {len(alerts)} "
          f"({true_alerts} correct, {false_alerts} false)")
    if alerts:
        print(f"  Alert precision: {true_alerts / len(alerts):.2f}")
    by_source = {}
    for i, a in enumerate(alerts):
        source = a["source"].split("_")[0]
        total, correct = by_source.get(source, (0, 0))
        by_source[source] = (total + 1, correct + (i in used_alerts))
    for source in ("RGB", "THERMAL", "PHONE"):
        total, correct = by_source.get(source, (0, 0))
        print(f"  {source} alerts: {total} ({correct} correct)")
    if matches:
        errors = [d for _, d in matches.values()]
        first = min(float(a["simulation_time_s"]) for a, _ in matches.values())
        print(f"  Localisation error: mean {sum(errors) / len(errors):.2f} m, max {max(errors):.2f} m")
        print(f"  Time to first correct alert: {first:.0f} s")

    # Thermal camera: which victims produced a warm-body detection within MATCH_RADIUS
    thermal = []
    for drone in DRONES:
        path = LOG_DIR / f"{drone}_thermal.csv"
        if path.exists():
            thermal += read_csv(path)
    if thermal:
        print(f"\nThermal detections: {len(thermal)} warm blobs in the frames")
        errors = []
        for kind in ["FULL", "PARTIAL", "HIDDEN"]:
            group = [v for v in victims if v["visibility"] == kind]
            found = 0
            for v in group:
                near = [math.hypot(float(t["x_m"]) - v["x_m"], float(t["y_m"]) - v["y_m"]) for t in thermal]
                near = [d for d in near if d <= MATCH_RADIUS]
                if near:
                    found += 1
                    errors.append(min(near))
            print(f"  THERMAL {kind:8s}: {found} / {len(group)}")
        far = sum(1 for t in thermal if min(math.hypot(float(t["x_m"]) - v["x_m"], float(t["y_m"]) - v["y_m"])
                                            for v in victims) > MATCH_RADIUS)
        print(f"  Thermal blobs not near any victim: {far}")
        if errors:
            print(f"  Thermal localisation error: mean {sum(errors) / len(errors):.2f} m")

    phone_file = LOG_DIR / "phone_estimates.csv"
    if phone_file.exists():
        estimates = list({e["phone"]: e for e in read_csv(phone_file)}.values())   # last estimate of each phone
        owners = {v["victim"].replace("Victim", "Phone"): v for v in victims}
        errors = []
        print(f"\nPhones located by the vehicle: {len(estimates)} of {len(victims)}")
        for e in estimates:
            owner = owners.get(e["phone"])
            if owner is None:
                continue
            error = math.hypot(float(e["estimated_x_m"]) - owner["x_m"], float(e["estimated_y_m"]) - owner["y_m"])
            errors.append(error)
            print(f"  {e['phone']} ({owner['visibility']}): {e['readings']} readings from {e['drones']}, "
                  f"error {error:.2f} m, {e['result']}")
        if errors:
            print(f"  Phone localisation error: mean {sum(errors) / len(errors):.2f} m, max {max(errors):.2f} m")

    print("\nDetection by visibility (found / seen by camera / total):")
    for kind in ["FULL", "PARTIAL", "HIDDEN"]:
        group = [j for j, v in enumerate(victims) if v["visibility"] == kind]
        found = sum(1 for j in group if j in matches)
        seen = sum(1 for j in group if observed[victims[j]["victim"]])
        print(f"  {kind:8s}: {found} / {seen} / {len(group)}")

    print("\nVictims inside the camera view at least once:")
    for v in victims:
        hits = observed[v["victim"]]
        first = f"first at {hits[0][1]:.0f} s by {hits[0][0]}" if hits else "never"
        j = victims.index(v)
        found = (f"FOUND ({matches[j][0]['source']}) by {matches[j][0]['reporting_drone']} at "
                 f"{float(matches[j][0]['simulation_time_s']):.0f} s, error {matches[j][1]:.1f} m"
                 if j in matches else "not found")
        print(f"  {v['victim']} ({v['visibility']}): {len(hits)} frame(s), {first} | {found}")


if __name__ == "__main__":
    main()
