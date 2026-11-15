"""Simulated rescue dispatch in the vehicle, not a real emergency communications service.

Receives two kinds of messages from the drone controllers via the local
filesystem:

  - Camera candidate positions (alert_*.json), sent as soon as a drone sees
    a possible person in its RGB image (YOLO) or a warm body in its thermal
    image. Nearby repeat reports, also from the other camera, are merged.
  - Phone-signal readings (rssi_*.json): the strength of each phone beacon a
    drone heard, with the drone position. The dispatch collects the readings
    of all drones per phone. When no drone has heard a phone for PHONE_SILENCE
    seconds, the phone is located by fitting the path-loss model to all its
    readings. The result is accepted only if the drones heard the phone from
    all around that position (no gap wider than MAX_BEARING_GAP in the
    directions the readings were taken from); otherwise the
    dispatch waits for more readings, for example from the drone that takes
    over the lanes of a drone gone for a battery swap. It also waits until at
    least MIN_PHONE_DRONES different drones have heard the phone: one drone
    flying parallel lanes can give a fit that looks good but is far off, and
    such an alert would not be merged with a camera alert of the same person
    raised later. When every drone has
    reported that its mission is finished, the remaining phones are located
    with what there is (at least MIN_PHONE_READINGS readings). A located phone is reported as an
    alert, unless an alert already exists within CONFIRM_RADIUS, which the
    phone then confirms. Readings that arrive after a phone alert keep being
    collected; when the phone falls silent again with REFINE_FACTOR times
    as many readings, its position is computed again and the alert updated.
"""
from controller import Robot
from pathlib import Path
import csv
import json
import math
import os
import time

import numpy as np

SCENARIO = 'sar_vehicle_random_victims'
root = Path(__file__).resolve().parents[2]
inbox = root / 'runtime' / 'rescue_dispatch' / SCENARIO
report = root / 'results' / 'mission_logs' / SCENARIO
inbox.mkdir(parents=True, exist_ok=True)
report.mkdir(parents=True, exist_ok=True)

CAMERA_MERGE_RADIUS = 2.3  # m; two camera reports closer than this are the same person
CONFIRM_RADIUS = 3.5       # m; a phone this close to an existing alert belongs to that person
PHONE_SILENCE = 20.0       # s without a reading before a phone is located
MAX_BEARING_GAP = 160.0    # deg; readings from one side only (a straight pass) are ambiguous
AREA_HALF = 50.0           # m, half the side of the search area
MIN_PHONE_READINGS = 30
MIN_PHONE_DRONES = 2       # drones that must have heard a phone before it is located early
REFINE_FACTOR = 1.2        # more readings needed before a phone alert is located again
SEARCH_HALF_WIDTH = 20.0   # m around the strongest reading
GRID_STEP = 0.25           # m
VICTIM_HEIGHT = 0.2        # m, a phone lying on the ground

# An isolated new experiment: clear old dispatch messages BEFORE drones take off.
for pattern in ('alert_*.json', 'rssi_*.json'):
    for stale in inbox.glob(pattern):
        try:
            stale.unlink()
        except OSError:
            pass

ALERT_HEADER = ['simulation_time_s', 'alert_number', 'reporting_drone',
                'estimated_x_m', 'estimated_y_m', 'confidence', 'status',
                'source', 'coordinate_system', 'evidence_image']
csv_path = report / 'rescue_team_alerts.csv'
with csv_path.open('w', newline='', encoding='utf-8') as file:
    csv.writer(file).writerow(ALERT_HEADER)
phone_path = report / 'phone_estimates.csv'
with phone_path.open('w', newline='', encoding='utf-8') as file:
    csv.writer(file).writerow([
        'simulation_time_s', 'phone', 'readings', 'drones', 'estimated_x_m', 'estimated_y_m',
        'fit_rms_db', 'result'
    ])


def locate_phone(readings):
    """Phone position that best explains the readings (least squares on a grid).

    Model: rssi = P - 20 log10(d), d = 3-D distance from the drone. The
    unknown P (transmit power and constant losses, e.g. debris) is the mean
    over the readings for each candidate position; the position with the
    smallest spread of the residuals wins.
    """
    r = np.array([[m['x'], m['y'], m['z'], m['rssi']] for m in readings])
    cx, cy = r[np.argmax(r[:, 3]), :2]
    offsets = np.arange(-SEARCH_HALF_WIDTH, SEARCH_HALF_WIDTH + GRID_STEP / 2, GRID_STEP)
    gx, gy = np.meshgrid(np.clip(cx + offsets, -AREA_HALF, AREA_HALF),
                         np.clip(cy + offsets, -AREA_HALF, AREA_HALF))
    d = np.sqrt((gx[..., None] - r[:, 0]) ** 2 + (gy[..., None] - r[:, 1]) ** 2
                + (r[:, 2] - VICTIM_HEIGHT) ** 2)
    residual = r[:, 3] + 20.0 * np.log10(d)
    cost = residual.var(axis=-1)
    i = np.unravel_index(np.argmin(cost), cost.shape)
    return float(gx[i]), float(gy[i]), float(np.sqrt(cost[i]))


def surrounded(readings, x, y):
    """True if the phone at (x, y) was heard from all around, not from one side only."""
    bearings = sorted(math.degrees(math.atan2(m['y'] - y, m['x'] - x)) for m in readings)
    gaps = [b - a for a, b in zip(bearings, bearings[1:])] + [bearings[0] + 360.0 - bearings[-1]]
    return max(gaps) < MAX_BEARING_GAP


def add_alert(now, drone, x, y, confidence, status, source, coordinate_system, evidence):
    """Store a new unique alert and append it to the alerts CSV; returns its alert number."""
    unique_alerts.append((x, y))
    index = len(unique_alerts)
    row = [now, index, drone, x, y, confidence, status, source, coordinate_system, evidence]
    alert_rows.append(row)
    with csv_path.open('a', newline='', encoding='utf-8') as file:
        csv.writer(file).writerow(row)
    return index


def update_alert(index, x, y):
    """New position for an alert: the whole alert file is rewritten."""
    unique_alerts[index - 1] = (x, y)
    alert_rows[index - 1][3:5] = [x, y]
    temp = csv_path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(ALERT_HEADER)
        writer.writerows(alert_rows)
    for _ in range(50):
        try:
            os.replace(temp, csv_path)
            return
        except PermissionError:          # the dashboard is reading the file
            time.sleep(0.01)


def log_phone(now, phone_id, phone, x, y, rms, result):
    """Log the estimated position of one phone; returns the drones that heard it."""
    drones = sorted({m['drone'] for m in phone['readings']})
    with phone_path.open('a', newline='', encoding='utf-8') as file:
        csv.writer(file).writerow([round(now, 2), phone_id, len(phone['readings']),
                                   ' / '.join(drones), round(x, 2), round(y, 2), round(rms, 2), result])
    return drones


robot = Robot()
step_ms = int(robot.getBasicTimeStep())
next_poll_s = 0.0
unique_alerts = []
alert_sources = []
alert_rows = []
seen_ids = set()
phones = {}            # phone id -> readings, last reading time, attempts, result, own alert
swarm_folder = None    # status messages of the drones of this run


def mission_over():
    """True when every drone reports DONE in its status message."""
    global swarm_folder
    if swarm_folder is None:
        try:
            run_id = json.loads((root / 'runtime' / 'run_config.json').read_text(encoding='utf-8'))['run_id']
        except (OSError, ValueError, KeyError):
            return False
        swarm_folder = root / 'runtime' / 'swarm' / run_id
    states = []
    for path in swarm_folder.glob('status_*.json'):
        try:
            states.append(json.loads(path.read_text(encoding='utf-8')).get('state'))
        except (OSError, ValueError):
            return False
    return len(states) == 3 and all(state == 'DONE' for state in states)


print('[RESCUE DISPATCH] Vehicle ground station ready; listening for RGB-YOLO candidates '
      'and phone signals.', flush=True)
while robot.step(step_ms) != -1:
    now = float(robot.getTime())
    if now < next_poll_s:
        continue
    next_poll_s = now + 0.5

    for path in sorted(inbox.glob('alert_*.json')):
        try:
            msg = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        try:
            path.unlink()
        except OSError:
            pass
        if msg.get('scenario') != SCENARIO or msg.get('kind') != 'SAR_POSSIBLE_PERSON_V1':
            continue
        eid = str(msg.get('event_id', ''))
        if not eid or eid in seen_ids:
            continue
        seen_ids.add(eid)
        x, y = float(msg['estimated_x_m']), float(msg['estimated_y_m'])
        # Cross-drone de-duplication of spatially close estimates. This is a
        # heuristic; sufficiently inaccurate estimates could still duplicate.
        match = next((k for k, item in enumerate(unique_alerts)
                      if math.hypot(x - item[0], y - item[1])
                      < (CAMERA_MERGE_RADIUS if alert_sources[k] == 'CAMERA' else CONFIRM_RADIUS)), None)
        if match is not None:
            print(f'[RESCUE DISPATCH] Nearby repeat report merged into alert #{match + 1}: '
                  f"{msg['drone']} ({x:.1f}, {y:.1f})", flush=True)
            continue
        index = add_alert(msg['simulation_time_s'], msg['drone'], x, y, msg['confidence'],
                          msg['status'], msg['source'], msg['coordinate_system'],
                          msg.get('evidence_image', ''))
        alert_sources.append('CAMERA')
        seen = 'a warm body (thermal)' if msg['source'].startswith('THERMAL') else 'a possible person'
        print(f'[RESCUE TEAM] ALERT #{index}: {msg["drone"]} saw {seen} '
              f'at local XY=({x:.2f}, {y:.2f}) m; confidence={msg["confidence"]:.2f}. '
              f'Human verification required.', flush=True)

    for path in sorted(inbox.glob('rssi_*.json')):
        try:
            msg = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        try:
            path.unlink()
        except OSError:
            pass
        if msg.get('kind') != 'SAR_PHONE_RSSI_V1':
            continue
        for reading in msg['readings']:
            reading['drone'] = msg['drone']
            phone = phones.setdefault(reading['phone'], {'readings': [], 'last': 0.0, 'tried': 0,
                                                          'done': False, 'alert': None, 'used': 0})
            phone['readings'].append(reading)
            phone['last'] = max(phone['last'], reading['t'])

    finished = mission_over()
    for phone_id, phone in phones.items():
        count = len(phone['readings'])
        if phone['alert'] is not None and now - phone['last'] >= PHONE_SILENCE and (
                count >= REFINE_FACTOR * phone['used'] or (finished and count > phone['used'])):
            phone['used'] = count
            x, y, rms = locate_phone(phone['readings'])
            old = unique_alerts[phone['alert'] - 1]
            if math.hypot(x - old[0], y - old[1]) > 0.5:
                update_alert(phone['alert'], round(x, 2), round(y, 2))
                log_phone(now, phone_id, phone, x, y, rms, f"updates alert #{phone['alert']}")
                print(f"[RESCUE TEAM] ALERT #{phone['alert']} updated: phone {phone_id} now located at "
                      f'({x:.2f}, {y:.2f}) m from {count} readings', flush=True)
            continue
        if phone['done'] or now - phone['last'] < PHONE_SILENCE or count < MIN_PHONE_READINGS:
            continue
        if phone['tried'] == len(phone['readings']) and not finished:
            continue                       # nothing new since the last attempt
        if len({m['drone'] for m in phone['readings']}) < MIN_PHONE_DRONES and not finished:
            continue                       # heard by one drone only: wait for another one
        phone['tried'] = len(phone['readings'])
        x, y, rms = locate_phone(phone['readings'])
        if not surrounded(phone['readings'], x, y) and not finished:
            continue                       # heard from one side only: wait for more readings
        phone['done'] = True
        phone['used'] = len(phone['readings'])
        match = next((k for k, item in enumerate(unique_alerts)
                      if math.hypot(x - item[0], y - item[1]) < CONFIRM_RADIUS), None)
        if match is not None:
            result = f'confirms alert #{match + 1}'
            drones = log_phone(now, phone_id, phone, x, y, rms, result)
            print(f'[RESCUE DISPATCH] Phone {phone_id} located at ({x:.1f}, {y:.1f}) m '
                  f'confirms alert #{match + 1}', flush=True)
        else:
            strongest = max(phone['readings'], key=lambda m: m['rssi'])['drone']
            index = add_alert(round(now, 2), strongest, round(x, 2), round(y, 2), '',
                              'UNVERIFIED_PHONE_SIGNAL', 'PHONE_RSSI', 'LOCAL_WEBOTS_XY_METERS', '')
            alert_sources.append('PHONE')
            phone['alert'] = index
            drones = log_phone(now, phone_id, phone, x, y, rms, f'new alert #{index}')
            print(f'[RESCUE TEAM] ALERT #{index}: phone signal {phone_id} located at local '
                  f'XY=({x:.2f}, {y:.2f}) m from {len(phone["readings"])} readings '
                  f'({", ".join(drones)}). Possibly a buried person; human verification required.',
                  flush=True)
