"""Run the full Webots mission several times without supervision.

Each run uses its own seed (victim positions and which drone starts with a
low battery). Webots is started in fast mode, the supervisor closes it when
all drones have landed, and the logs of the run are copied to

    results/experiments/<date_time>/seed_<seed>/

together with the console output and the output of evaluate_mission.py.
At the end a summary table of all runs is written to summary.csv.

Usage (from C:\\FYP_Drone_Swarm):
    venv\\Scripts\\python webots_simulation\\run_experiments.py
    venv\\Scripts\\python webots_simulation\\run_experiments.py --seeds 11 22 33
    venv\\Scripts\\python webots_simulation\\run_experiments.py --seeds 11 22 33 --night
    venv\\Scripts\\python webots_simulation\\run_experiments.py --webots "D:\\Webots\\msys64\\mingw64\\bin\\webots.exe"
"""

import argparse
import csv
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORLD = ROOT / "worlds" / "sar_vehicle_random_victims.wbt"
LOG_DIR = ROOT / "results" / "mission_logs" / "sar_vehicle_random_victims"
RUNTIME = ROOT / "runtime"
DEFAULT_WEBOTS = Path(r"C:\Users\wasan\AppData\Local\Programs\Webots\msys64\mingw64\bin\webots.exe")
DEFAULT_SEEDS = [101, 202, 303, 404, 505]
WALL_LIMIT = 60 * 60          # s of real time allowed for one run

# Lines of evaluate_mission.py output collected into summary.csv
PATTERNS = {
    "coverage_percent": r"Coverage: ([\d.]+) %",
    "alerts": r"Alerts at the rescue vehicle: (\d+)",
    "correct_alerts": r"\((\d+) correct",
    "false_alerts": r"correct, (\d+) false\)",
    "loc_error_mean_m": r"Localisation error: mean ([\d.]+) m",
    "loc_error_max_m": r"Localisation error: mean [\d.]+ m, max ([\d.]+) m",
    "first_alert_s": r"Time to first correct alert: (\d+) s",
    "full_found": r"^\s+FULL\s+: (\d+) /",
    "partial_found": r"^\s+PARTIAL\s+: (\d+) /",
    "hidden_found": r"^\s+HIDDEN\s+: (\d+) /",
    "rgb_alerts": r"RGB alerts: (\d+)",
    "thermal_alerts": r"THERMAL alerts: (\d+)",
    "thermal_full": r"THERMAL FULL\s+: (\d+) /",
    "thermal_partial": r"THERMAL PARTIAL\s+: (\d+) /",
    "thermal_hidden": r"THERMAL HIDDEN\s+: (\d+) /",
    "thermal_false_blobs": r"Thermal blobs not near any victim: (\d+)",
    "phone_alerts": r"PHONE alerts: (\d+)",
    "phone_correct": r"PHONE alerts: \d+ \((\d+) correct",
    "phones_located": r"Phones located by the vehicle: (\d+)",
    "phone_error_mean_m": r"Phone localisation error: mean ([\d.]+) m",
    "lanes_left": r"Lanes still pending at the end: (\d+)",
    "battery_swaps": r"BATTERY_SWAPPED_SIMULATED: (\d+)",
    "min_separation_m": r"Smallest distance between two flying drones: ([\d.]+) m",
    "avoidance": r"Collision-avoidance manoeuvres: (\d+)",
    "holds": r"holds before the vehicle: (\d+)",
    "crashes": r"crashes: (\d+)",
}


def mission_end(log_dir):
    """Time of the last landing over the three drones (s), from the event logs."""
    last = 0.0
    for path in log_dir.glob("sar_drone_*_events.csv"):
        with path.open(encoding="utf-8") as file:
            for row in csv.DictReader(file):
                if row["event"] == "LANDED":
                    last = max(last, float(row["time_s"]))
    return last


def run_once(webots, seed, out_dir, night=False):
    """Run one complete mission in Webots (fast mode) with the given seed and save its results."""
    env = dict(os.environ, SAR_VICTIM_SEED=str(seed), SAR_BATCH="1", SAR_NIGHT="1" if night else "0")
    console = out_dir / "console.txt"
    for folder in ("rgb_evidence", "thermal_evidence"):     # images of earlier runs are already saved
        shutil.rmtree(LOG_DIR / folder, ignore_errors=True)
    print(f"\n=== Seed {seed}: Webots running (fast mode) ...", flush=True)
    start = time.time()
    with console.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(webots), "--mode=fast", "--minimize", "--batch", "--stdout", "--stderr", str(WORLD)],
            stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            process.wait(timeout=WALL_LIMIT)
        except subprocess.TimeoutExpired:
            process.kill()
            print("    stopped: real-time limit reached", flush=True)
    print(f"    finished in {(time.time() - start) / 60:.1f} min", flush=True)

    shutil.copytree(LOG_DIR, out_dir / "mission_logs")
    shutil.copy2(RUNTIME / "run_config.json", out_dir / "run_config.json")

    evaluation = subprocess.run([sys.executable, str(ROOT / "evaluate_mission.py")],
                                capture_output=True, text=True, encoding="utf-8")
    text = evaluation.stdout + evaluation.stderr
    (out_dir / "evaluation.txt").write_text(text, encoding="utf-8")

    row = {"seed": seed, "night": int(night), "mission_end_s": round(mission_end(LOG_DIR), 1)}
    for key, pattern in PATTERNS.items():
        match = re.search(pattern, text, re.MULTILINE)
        row[key] = match.group(1) if match else ""
    print("    " + ", ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    return row


def main():
    """Run a batch of missions, one per seed, and write a summary CSV of all runs."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--webots", type=Path, default=DEFAULT_WEBOTS)
    parser.add_argument("--night", action="store_true", help="run the missions at night")
    args = parser.parse_args()
    if not args.webots.exists():
        sys.exit(f"Webots not found at {args.webots}; pass its path with --webots")

    folder = ROOT / "results" / "experiments" / (datetime.now().strftime("%Y%m%d_%H%M")
                                                  + ("_night" if args.night else ""))
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in args.seeds:
        out_dir = folder / f"seed_{seed}"
        out_dir.mkdir()
        rows.append(run_once(args.webots, seed, out_dir, args.night))
        with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"\nAll runs done. Results in {folder}", flush=True)


if __name__ == "__main__":
    main()
