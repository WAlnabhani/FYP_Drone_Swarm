"""SAR drone controller: sector search, simulated battery, swaps and task handover.

Each drone owns one sector of the search area and searches it lane by lane
(boustrophedon). When its simulated battery reaches the charge needed to fly
home safely, it hands its unfinished lanes to the drone with the best battery,
returns to its pad next to the rescue vehicle, lands and waits for a manual
battery swap (2 minutes). It then takes off again and asks the busiest drone
for part of its remaining lanes. While searching, every camera frame is
analysed by the fine-tuned YOLOv8s detector; each person found is located on
the ground and reported at once to the rescue vehicle (perception.py). The
phone receiver measures the signal of the victims' phones and sends the
readings to the vehicle, which locates people hidden under debris (phone.py).
The thermal camera finds warm bodies in the same frames, also at night
(thermal.py). Every
analysed frame is logged with the drone pose, so coverage is computed from
what the camera actually saw.
"""

import csv
import json
import math
import time
from pathlib import Path

PROCESS_START = time.time()     # before the detector is loaded, which takes several seconds

from controller import Robot

import coverage
from battery import Battery
from flight import Flight
from perception import Detector
from phone import PhoneReceiver
from thermal import ThermalCamera
from swarm import Swarm

SCENARIO = "sar_vehicle_random_victims"
ROOT = Path(__file__).resolve().parents[2]
RUN_CONFIG = ROOT / "runtime" / "run_config.json"

SEARCH_ALTITUDE = 10.0          # m; the only flight altitude: same image size (12.9 x 7.2 m) for every drone
SECTOR_COUNT = 3
DRONES = {
    # column (west, middle, east), pad next to the vehicle, first lane starts west (-1) or east (+1).
    # The pads lie half-way between two lanes of the middle column (y = 0 and y = -10.8), so a
    # drone waiting above its pad is never in the way of the searching drone.
    "SAR Drone 1": {"sector": 0, "pad": (-4.5, -5.4), "start_side": -1},
    "SAR Drone 2": {"sector": 1, "pad": (0.0, -5.4), "start_side": -1},
    "SAR Drone 3": {"sector": 2, "pad": (4.5, -5.4), "start_side": -1},
}
TAKEOFF_GAP = 3.0               # s between the first take-offs of the drones

SEARCH_SPEED = 1.2              # m/s
TRANSIT_SPEED = 1.3             # m/s (limited by the safe tilt command)
APPROACH_GAIN = 0.8             # 1/s, slows down near a waypoint
WAYPOINT_TOLERANCE = 1.0        # m
ALTITUDE_TOLERANCE = 0.5        # m
FRAME_INTERVAL = 4.0            # s; ~5 m between frames, the image is 10.9 m long
LANDING_RATE = 0.5              # m/s while high
TOUCHDOWN_RATE = 0.2            # m/s for the last 2 m
SWAP_DURATION = 120.0           # s, manual battery swap at the vehicle
MESSAGE_INTERVAL = 0.5          # s between status updates / message checks
MIN_RECEIVER_BATTERY = 40.0     # % a drone needs to accept handed-over lanes
REQUEST_TIMEOUT = 10.0          # s to wait for an answer to a work request
# Collision avoidance (all drones fly at the same altitude, so it is horizontal):
# when two drones come closer than SAFE_HORIZONTAL and are not moving apart, the one
# without right of way steps sideways out of the other's path and waits there.
# Right of way: a searching drone before a travelling one, then the lower number.
SAFE_HORIZONTAL = 4.0           # m (pads are 4.5 m apart)
SAFE_VERTICAL = 3.0             # m; only matters while climbing or landing
PAD_COLUMN = 1.0                # m; two drones straight above their own pads never conflict
PAD_AREA = 12.0                 # m; no take-off or landing while another drone crosses this area
CLEAR_MARGIN = 1.0              # m extra before giving way ends (avoids on/off flicker)
HARD_LIMIT = 2.5                # m; closer than this both drones stop, whoever has right of way
SIDESTEP_SPEED = 1.0            # m/s
AIRBORNE = ("TAKEOFF", "WORK", "WAIT_WORK", "RETURN", "LAND")
# States in which a drone holds lanes it cannot fly at the moment
GROUNDED_WITH_TASKS = ("RETURN", "LAND", "SWAP")


class SarDrone:
    """One search drone: flies its lanes, detects victims, manages its battery and coordinates with the swarm."""
    def __init__(self):
        """Set up the flight controller, sensors (RGB, thermal, phone), battery, swarm link and log files."""
        self.robot = Robot()
        self.timestep = int(self.robot.getBasicTimeStep())
        self.dt = self.timestep / 1000.0
        self.name = self.robot.getName()
        self.cfg = DRONES[self.name]
        self.flight = Flight(self.robot, self.timestep)
        self.camera = self.robot.getDevice("camera")
        # A fresh image every 128 ms keeps the picture close to the logged pose
        # (at most ~0.15 m apart) without rendering 1280x720 every 8 ms.
        self.camera.enable(128)
        self.robot.getDevice("camera pitch").setPosition(1.57)   # straight down
        self.detector = Detector(self.camera, self.name, SCENARIO,
                                 ROOT / "results" / "mission_logs" / SCENARIO / "rgb_evidence")

        log_dir = ROOT / "results" / "mission_logs" / SCENARIO
        log_dir.mkdir(parents=True, exist_ok=True)
        me = self.name.lower().replace(" ", "_")
        self.events_file = log_dir / f"{me}_events.csv"
        self.flight_file = log_dir / f"{me}_flight.csv"
        self.frames_file = log_dir / f"{me}_frames.csv"
        self._new_csv(self.events_file, ["time_s", "drone", "event", "details"])
        self._new_csv(self.flight_file, ["time_s", "x_m", "y_m", "altitude_m", "yaw_rad",
                                         "state", "battery_percent", "task"])
        self._new_csv(self.frames_file, ["time_s", "x_m", "y_m", "altitude_m", "yaw_rad",
                                         "footprint_across_m", "footprint_along_m", "task",
                                         "detections", "alerts_sent", "inference_ms"])

        self.start_wall_time = PROCESS_START
        self.state = "WAIT_CONFIG"
        self.battery = None
        self.swarm = None
        self.queue = []                 # tasks still to do, in order
        self.current = None             # task being flown
        self.legs = []                  # (x, y, altitude, speed, is_sweep)
        self.swap_until = None
        self.request_deadline = None
        self.requests_sent = 0
        self.next_frame_time = 0.0
        self.next_message_time = 0.0
        self.next_log_time = 0.0
        self.last_xy = None
        self.number = int(self.name.split()[-1])
        self.partners = []
        self.avoiding = False
        self.clearance_since = 0.0
        self.edge_x = None
        self.battery_return = False
        self.first_launch = True
        self.holding = False
        self.phone = None
        self.thermal = None

    # ---------------------------------------------------------------- logging
    @staticmethod
    def _new_csv(path, header):
        """Create a CSV log file with its header row."""
        with path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(header)

    @staticmethod
    def _append(path, row):
        """Append one row to a CSV log file."""
        with path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(row)

    def event(self, name, details=""):
        """Log a mission event (e.g. LOW_BATTERY, LANDED) to the events file and the console."""
        self._append(self.events_file, [round(self.robot.getTime(), 2), self.name, name, details])
        print(f"[{self.name}] {name} {details}", flush=True)

    # ------------------------------------------------------------------ setup
    def load_run_config(self):
        """Wait for the supervisor's config of this run (seed, starting charges)."""
        try:
            config = json.loads(RUN_CONFIG.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if config.get("created", 0) < self.start_wall_time - 30.0:
            return False                       # left over from an earlier run
        self.battery = Battery(config["battery_start"][self.name])
        self.swarm = Swarm(ROOT / "runtime", config["run_id"], self.name)
        self.phone = PhoneReceiver(self.robot, self.timestep, self.name,
                                   ROOT / "runtime" / "rescue_dispatch" / SCENARIO,
                                   config["seed"] * 10 + self.number)
        self.thermal = ThermalCamera(self.robot, self.timestep, self.name, SCENARIO,
                                     ROOT / "results" / "mission_logs" / SCENARIO / "thermal_evidence",
                                     ROOT / "runtime" / "rescue_dispatch" / SCENARIO,
                                     ROOT / "results" / "mission_logs" / SCENARIO
                                     / f"{self.name.lower().replace(' ', '_')}_thermal.csv",
                                     config["seed"] * 10 + self.number + 5)

        fov = self.camera.getFov()
        width, height = self.camera.getWidth(), self.camera.getHeight()
        max_spacing = coverage.lane_spacing(SEARCH_ALTITUDE, fov, width, height)
        across, along = coverage.footprint(SEARCH_ALTITUDE, fov, width, height)
        self.queue, spacing = coverage.sector_tasks(self.cfg["sector"], SECTOR_COUNT, across, along,
                                                    max_spacing, self.cfg["start_side"])
        # Inner edge of an outer column: the lane end nearest to the vehicle (none for the middle).
        ends = [x for t in self.queue for x in (t["x0"], t["x1"])]
        middle = (SECTOR_COUNT - 1) / 2.0
        if self.cfg["sector"] < middle:
            self.edge_x = max(ends)
        elif self.cfg["sector"] > middle:
            self.edge_x = min(ends)
        self.event("MISSION_PLANNED",
                   f"sector={self.cfg['sector'] + 1}; lanes={len(self.queue)}; "
                   f"lane_spacing_m={spacing:.2f}; footprint_m={across:.2f}x{along:.2f}; "
                   f"battery_start={self.battery.percent:.1f}")
        return True

    # ------------------------------------------------------------- movement
    def goto(self, x, y, altitude, speed):
        """Fly towards (x, y, altitude); True once there."""
        f = self.flight
        f.target_altitude = altitude
        dx, dy = x - f.x, y - f.y
        distance = math.hypot(dx, dy)
        if distance < WAYPOINT_TOLERANCE and abs(f.altitude - altitude) < ALTITUDE_TOLERANCE:
            f.update(0.0, 0.0)
            return True
        v = min(speed, APPROACH_GAIN * distance)
        if abs(f.altitude - altitude) > 2.0:      # climb or descend before moving on
            v = 0.0
        f.update(v * dx / distance if distance > 1e-6 else 0.0,
                 v * dy / distance if distance > 1e-6 else 0.0)
        return False

    def legs_to(self, x, y):
        """Legs to a point at the search altitude.

        The outer drones never cut across the middle column: between their pad and
        their column they fly along the pad row (half-way between two middle lanes)
        and along the inner edge of their own column.
        """
        f = self.flight
        legs = []
        if self.edge_x is not None:
            pad_y = self.cfg["pad"][1]
            if self.distance_home() < PAD_AREA:                         # leaving the vehicle
                legs = [(self.edge_x, pad_y), (self.edge_x, y)]
            elif math.hypot(x - self.cfg["pad"][0], y - pad_y) < 1.0:   # going home
                legs = [(self.edge_x, f.y), (self.edge_x, pad_y)]
        return [(lx, ly, SEARCH_ALTITUDE, TRANSIT_SPEED, False) for lx, ly in legs + [(x, y)]]

    def start_task(self, task):
        """Start a lane: fly to its start point, then sweep it at search altitude and speed."""
        self.current = task
        self.legs = self.legs_to(task["x0"], task["y"])
        self.legs.append((task["x1"], task["y"], SEARCH_ALTITUDE, SEARCH_SPEED, True))
        self.event("TASK_STARTED", f"task={task['id']}; y={task['y']}; "
                                   f"x={task['x0']:.1f}->{task['x1']:.1f}")

    def go_home(self):
        """Drop the current lane and fly back to this drone's landing pad."""
        pad = self.cfg["pad"]
        self.current = None
        self.legs = self.legs_to(pad[0], pad[1])
        self.state = "RETURN"

    # ----------------------------------------------------- coordination
    def pending_count(self):
        """Number of lanes this drone still has to fly (queued plus current)."""
        return len(self.queue) + (1 if self.current else 0)

    def remaining_tasks(self):
        """Unfinished work: the rest of the lane being swept plus the queue."""
        tasks = []
        if self.current is not None:
            task = dict(self.current)
            if self.legs and self.legs[-1][4] and len(self.legs) == 1:
                task["x0"] = round(self.flight.x, 2)     # part of the lane already swept
                task["id"] = task["id"] + "-rest"
            tasks.append(task)
        return tasks + self.queue

    def exchange_messages(self, now):
        """Publish this drone's status and handle messages from the other drones.

        Incoming lane hand-overs are added to the queue, and work requests are
        answered with lanes that have not been started yet.
        """
        f = self.flight
        self.swarm.publish_status({
            "drone": self.name, "time": round(now, 2), "state": self.state,
            "battery": round(self.battery.percent, 1), "x": round(f.x, 2), "y": round(f.y, 2),
            "z": round(f.altitude, 2), "over_pad": self.distance_home() < PAD_COLUMN,
            "column_active": self.state in ("TAKEOFF", "LAND") and self.distance_home() < PAD_COLUMN,
            "giving_way": self.avoiding, "holding": self.holding,
            "vx": round(f.vx, 2), "vy": round(f.vy, 2), "sweeping": self.sweeping(),
            "pending": self.pending_count(), "remaining_m": round(self.remaining_metres(), 1),
            "holds": sorted({int(t["id"][1:t["id"].index("L")]) for t in self.queue}),
        })

        self.partners = self.fresh_partners(now)

        for message in self.swarm.receive("handoff"):
            tasks = self.arrange(message["tasks"])
            self.queue = self.queue + tasks          # own column first, then the handed-over lanes
            self.event("TASKS_ACCEPTED", f"from={message['sender']}; count={len(tasks)}; "
                                         f"ids={','.join(t['id'] for t in tasks)}")
            if self.state == "WAIT_WORK":
                self.state = "WORK"
            elif self.state == "DONE":
                self.wait_for_clearance(now)

        for message in self.swarm.receive("request"):
            given = self.share_work(message["sender"])
            if not given:
                continue
            self.swarm.send("handoff", message["sender"], {"tasks": given})
            self.event("TASKS_DONATED", f"to={message['sender']}; count={len(given)}; "
                                        f"ids={','.join(t['id'] for t in given)}")

    def remaining_metres(self):
        """Length of lane still to sweep: rest of the current lane plus the queue."""
        total = sum(abs(t["x1"] - t["x0"]) for t in self.queue)
        if self.current is not None:
            sweeping = len(self.legs) == 1 and self.legs[0][4]
            start = self.flight.x if sweeping else self.current["x0"]
            total += abs(self.current["x1"] - start)
        return total

    def arrange(self, tasks):
        """Order received lanes so that two drones in one column never meet.

        Lanes of another column are flown from the top down, entering from the side of
        this drone's own column. Lanes of the own column (given back after the battery
        swap) are flown from the bottom up, entering from the side of the vehicle. So the
        helper works downwards and the owner upwards, always at least one lane apart.
        """
        own = all(t["id"].startswith(f"S{self.cfg['sector'] + 1}L") for t in tasks)
        tasks = sorted(tasks, key=lambda t: t["y"], reverse=not own)
        if own:
            entry_x = self.edge_x if self.edge_x is not None else self.cfg["pad"][0]
        else:
            entry_x = -coverage.AREA_HALF_X + (self.cfg["sector"] + 0.5) * 2.0 * coverage.AREA_HALF_X / SECTOR_COUNT
        for i, t in enumerate(tasks):
            west, east = sorted((t["x0"], t["x1"]))
            near, far = (west, east) if abs(west - entry_x) <= abs(east - entry_x) else (east, west)
            t["x0"], t["x1"] = (near, far) if i % 2 == 0 else (far, near)
        return tasks

    def share_work(self, asker):
        """Lanes to give back to a drone that asks for work after its battery swap."""
        if self.state in GROUNDED_WITH_TASKS:
            given, self.queue = self.queue, []      # cannot fly them now: give all
            return given
        if self.state != "WORK":
            return []
        # Lanes of the asker's own column that this drone has not started yet go back to it.
        own = f"S{DRONES[asker]['sector'] + 1}L"
        returned = [t for t in self.queue if t["id"].startswith(own)]
        self.queue = [t for t in self.queue if not t["id"].startswith(own)]
        return returned

    def fresh_partners(self, now):
        """Status of the other drones that was updated in the last 3 seconds."""
        return [s for s in self.swarm.others() if abs(now - s["time"]) < 3.0]

    def hand_over_and_return(self, now):
        """Low battery: hand the remaining lanes to the best partner, then fly home.

        A drone in the neighbouring column is preferred, then the one with the most
        charge left (minus a penalty for distance).
        """
        self.battery_return = True
        tasks = self.remaining_tasks()
        need = Battery.needed_to_return(self.distance_home())
        self.event("LOW_BATTERY", f"battery={self.battery.percent:.1f}; needed_to_return={need:.1f}")
        f = self.flight
        receivers = [s for s in self.fresh_partners(now)
                     if s["state"] in ("WORK", "WAIT_WORK") and s["battery"] >= MIN_RECEIVER_BATTERY]
        if tasks and receivers:
            # Prefer a drone in the neighbouring column, then the one with most charge left.
            sector = self.cfg["sector"]
            best = max(receivers, key=lambda s: (abs(DRONES[s["drone"]]["sector"] - sector) == 1,
                                                 s["battery"] - 0.3 * math.hypot(s["x"] - f.x, s["y"] - f.y)))
            self.swarm.send("handoff", best["drone"], {"tasks": tasks})
            self.event("TASKS_TRANSFERRED", f"to={best['drone']}; count={len(tasks)}; "
                                            f"ids={','.join(t['id'] for t in tasks)}")
            self.queue = []
        elif tasks:
            self.queue = tasks
            self.event("TASKS_KEPT", f"no_eligible_receiver; count={len(tasks)}")
        self.go_home()

    def sweeping(self):
        """True while the drone is flying along a lane (when camera frames are analysed)."""
        return self.state == "WORK" and bool(self.legs) and self.legs[0][4]

    def has_right_of_way(self, s):
        """True if drone s goes first: drones climbing or landing at the vehicle,
        then searching drones before travelling ones, then the lower number."""
        mine = (self.distance_home() < PAD_COLUMN and self.state in ("TAKEOFF", "LAND"), self.sweeping())
        theirs = (bool(s.get("column_active")), bool(s.get("sweeping")))
        if mine != theirs:
            return theirs > mine
        return int(s["drone"].split()[-1]) < self.number

    def avoid_conflict(self):
        """Step aside for a drone with right of way that comes too close; True while giving way."""
        f = self.flight
        margin = CLEAR_MARGIN if self.avoiding else 0.0
        over_pad = self.distance_home() < PAD_COLUMN
        threat = None
        for s in self.partners:
            apart = self.moving_apart(s)
            if s["state"] not in AIRBORNE:
                continue
            # A drone holding before the vehicle waits, still, until this one (straight
            # above its own pad) has landed or left; no need to give way to it.
            if over_pad and s.get("holding"):
                continue
            # Pads are 4.5 m apart: climbing or landing straight above them is safe.
            if over_pad and s.get("over_pad"):
                continue
            distance = math.hypot(s["x"] - f.x, s["y"] - f.y)
            if abs(s.get("z", 0.0) - f.altitude) >= SAFE_VERTICAL + margin:
                continue
            if distance < HARD_LIMIT and not apart:
                threat = s                           # far too close: stop, whoever goes first
                break
            if (distance < SAFE_HORIZONTAL + margin and not apart
                    and not s.get("giving_way") and self.has_right_of_way(s)):
                threat = s
                break
        if threat is None:
            if self.avoiding:
                self.avoiding = False
                self.event("CONFLICT_CLEARED")
            return False
        if not self.avoiding:
            self.avoiding = True
            self.event("COLLISION_AVOIDANCE",
                       f"give_way_to={threat['drone']}; "
                       f"distance_m={math.hypot(threat['x'] - f.x, threat['y'] - f.y):.1f}")
        f.target_altitude = f.altitude if self.state in ("TAKEOFF", "LAND") else SEARCH_ALTITUDE
        if not self.has_right_of_way(threat):
            f.update(0.0, 0.0)                       # it gives way to us: just stop
            return True
        f.update(*self.sidestep(threat))
        return True

    def sidestep(self, s):
        """Velocity that takes this drone sideways out of the other drone's path."""
        f = self.flight
        rx, ry = f.x - s["x"], f.y - s["y"]
        distance = math.hypot(rx, ry) or 1e-6
        vx, vy = s.get("vx", 0.0), s.get("vy", 0.0)
        speed = math.hypot(vx, vy)
        if speed < 0.2:                              # the other drone hovers: move straight away
            if distance >= SAFE_HORIZONTAL + CLEAR_MARGIN:
                return 0.0, 0.0
            return SIDESTEP_SPEED * rx / distance, SIDESTEP_SPEED * ry / distance
        nx, ny = -vy / speed, vx / speed             # perpendicular to its direction of flight
        offset = rx * nx + ry * ny                   # how far this drone is beside its path
        if offset < 0:
            nx, ny, offset = -nx, -ny, -offset
        if offset >= SAFE_HORIZONTAL + CLEAR_MARGIN:
            return 0.0, 0.0                          # out of its path: wait until it has passed
        return SIDESTEP_SPEED * nx, SIDESTEP_SPEED * ny

    def intended_velocity(self):
        """Where this drone is about to fly: towards its current waypoint."""
        f = self.flight
        if self.state in ("TAKEOFF", "LAND") or not self.legs or self.state not in AIRBORNE:
            return 0.0, 0.0
        x, y, _, speed, _ = self.legs[0]
        dx, dy = x - f.x, y - f.y
        distance = math.hypot(dx, dy)
        if distance < 1e-6:
            return 0.0, 0.0
        return speed * dx / distance, speed * dy / distance

    def moving_apart(self, s):
        """True if, with the present motions, the distance to this drone grows."""
        f = self.flight
        rx, ry = f.x - s["x"], f.y - s["y"]
        if math.hypot(rx, ry) < HARD_LIMIT:
            return False
        vx, vy = self.intended_velocity()
        return rx * (vx - s.get("vx", 0.0)) + ry * (vy - s.get("vy", 0.0)) > 0.05

    def possible_donors(self, now):
        """Drones holding not yet started lanes of this drone's column, or grounded drones holding lanes."""
        own = self.cfg["sector"] + 1
        return [s for s in self.fresh_partners(now)
                if (s["state"] == "WORK" and own in s.get("holds", []))
                or (s["state"] in GROUNDED_WITH_TASKS and s["pending"] >= 1)]

    def request_work(self, now):
        """Ask another drone for unstarted lanes; go home if nobody has any left."""
        donors = self.possible_donors(now)
        if not donors or self.requests_sent >= 2:
            self.event("NO_WORK_LEFT", "returning to base")
            self.go_home()
            return
        donor = donors[0]
        self.swarm.send("request", donor["drone"], {})
        self.requests_sent += 1
        self.request_deadline = now + REQUEST_TIMEOUT
        self.state = "WAIT_WORK"
        self.event("WORK_REQUESTED", f"from={donor['drone']}; own lanes it holds")

    def distance_home(self):
        """Horizontal distance from the drone to its landing pad (m)."""
        pad = self.cfg["pad"]
        return math.hypot(pad[0] - self.flight.x, pad[1] - self.flight.y)

    # ----------------------------------------------------------- states
    def step_work(self, now):
        """One control step of the search: follow the current leg or start the next lane."""
        if not self.legs:
            if self.current is not None:
                self.event("TASK_COMPLETED", f"task={self.current['id']}")
                self.current = None
            if self.queue:
                self.requests_sent = 0
                self.start_task(self.queue.pop(0))
            else:
                self.request_work(now)
            return
        x, y, altitude, speed, sweeping = self.legs[0]
        if self.goto(x, y, altitude, speed):
            self.legs.pop(0)
            if sweeping:
                self.take_frame(now)                 # last image reaches the wall at the lane end
        elif sweeping and now >= self.next_frame_time:
            self.next_frame_time = now + FRAME_INTERVAL
            self.take_frame(now)

    def take_frame(self, now):
        """Analyse one camera frame (RGB and thermal) and log where it was taken."""
        f = self.flight
        across, along = coverage.footprint(f.altitude, self.camera.getFov(),
                                           self.camera.getWidth(), self.camera.getHeight())
        boxes, alerts, inference_ms = self.detector.process(now, f.x, f.y, f.altitude, f.yaw)
        self.thermal.process(now, f.x, f.y, f.altitude, f.yaw)
        self._append(self.frames_file, [round(now, 2), round(f.x, 2), round(f.y, 2),
                                        round(f.altitude, 2), round(f.yaw, 3),
                                        round(across, 2), round(along, 2), self.current["id"],
                                        boxes, alerts, round(inference_ms)])

    def step_land(self, now):
        """One control step of the landing; starts the battery swap when needed."""
        f = self.flight
        pad = self.cfg["pad"]
        rate = LANDING_RATE if f.altitude > 2.0 else TOUCHDOWN_RATE
        # The set-point never runs far ahead of the drone, so the descent stays slow.
        f.target_altitude = max(f.altitude - 1.0, f.target_altitude - rate * self.dt, -0.5)
        f.update(0.5 * (pad[0] - f.x), 0.5 * (pad[1] - f.y))
        if f.altitude < 0.12:
            f.stop_motors()
            self.event("LANDED", f"xy=({f.x:.2f}, {f.y:.2f}); battery={self.battery.percent:.1f}")
            # Swap only when the battery sent the drone home or it still holds lanes;
            # a drone that simply finished its work stays landed.
            if self.battery_return or self.queue:
                self.battery_return = False
                self.swap_until = now + SWAP_DURATION
                self.state = "SWAP"
                self.event("BATTERY_SWAP_STARTED", f"duration_s={SWAP_DURATION:.0f}")
            else:
                self.state = "DONE"
                self.event("MISSION_FINISHED", "no tasks left for this drone")

    def step_swap(self, now):
        """Wait for the simulated battery swap, then rejoin the mission or finish."""
        self.flight.stop_motors()
        if now < self.swap_until:
            return
        self.battery.replace()
        self.event("BATTERY_SWAPPED_SIMULATED", "manual swap at the rescue vehicle; battery=100")
        self.requests_sent = 0
        if not self.queue and not self.possible_donors(now):
            self.state = "DONE"
            self.event("MISSION_FINISHED", "no tasks left after the battery swap")
            return
        self.wait_for_clearance(now)

    def wait_for_clearance(self, now):
        """Wait on the pad until the area above it is free for take-off."""
        self.state = "CLEARANCE"
        self.clearance_since = now

    def departure_clear(self, now):
        """May this drone take off now?"""
        if self.first_launch:
            # Mission start: the drones lift off one after the other, TAKEOFF_GAP apart.
            # Each climbs straight above its own pad and leaves in its own direction.
            return now >= 1.0 + TAKEOFF_GAP * (self.number - 1)
        if now - self.clearance_since < 2.0:        # let every status arrive first
            return False
        pad = self.cfg["pad"]
        for s in self.partners:
            number = int(s["drone"].split()[-1])
            if s["state"] == "CLEARANCE" and number < self.number:
                return False                         # lower number leaves first
            if (s["state"] in AIRBORNE and not s.get("over_pad")
                    and math.hypot(s["x"] - pad[0], s["y"] - pad[1]) < PAD_AREA):
                return False                         # someone is crossing the pad area
        return True

    def arrival_blocked(self):
        """Wait outside a pad where another drone is climbing or landing right now."""
        if self.distance_home() < PAD_COLUMN:
            return False
        f = self.flight
        for s in self.partners:
            # Not blocked by a drone that is giving way to this one, or when flying away from it.
            # Once holding, keep holding until that drone has landed or left (no stop-and-go).
            apart = self.moving_apart(s)
            if (s.get("column_active") and not s.get("giving_way")
                    and math.hypot(s["x"] - f.x, s["y"] - f.y) < PAD_AREA
                    and (self.holding or not apart)):
                return True
        return False

    def landing_clear(self):
        """Start the descent only when no other drone is flying through the pad area."""
        pad = self.cfg["pad"]
        return not any(s["state"] in AIRBORNE and not s.get("over_pad")
                       and math.hypot(s["x"] - pad[0], s["y"] - pad[1]) < PAD_AREA
                       for s in self.partners)

    def hold(self, reason):
        """Hover in place (e.g. while another drone takes off or lands nearby)."""
        if not self.holding:
            self.holding = True
            self.event("HOLDING", reason)
        self.flight.update(0.0, 0.0)

    def log_flight(self, now):
        """Write the drone's position, state and battery to the flight log once per second."""
        if now < self.next_log_time:
            return
        self.next_log_time = now + 1.0
        f = self.flight
        self._append(self.flight_file, [
            round(now, 2), round(f.x, 2), round(f.y, 2), round(f.altitude, 2),
            round(f.yaw, 3), self.state, round(self.battery.percent, 1),
            self.current["id"] if self.current else ""])

    def run(self):
        """Main loop: read the sensors and run the step of the current state until the simulation ends."""
        while self.robot.step(self.timestep) != -1:
            now = self.robot.getTime()
            f = self.flight
            f.read_sensors()
            if self.phone is not None:
                self.phone.update(now, f.x, f.y, f.altitude)

            if self.state == "WAIT_CONFIG":
                f.stop_motors()
                if self.load_run_config():
                    self.wait_for_clearance(now)
                continue

            if self.state == "CLEARANCE":
                f.stop_motors()
                if now >= self.next_message_time:
                    self.next_message_time = now + MESSAGE_INTERVAL
                    self.exchange_messages(now)
                if self.state == "CLEARANCE" and self.departure_clear(now):
                    self.first_launch = False
                    self.state = "TAKEOFF"
                    self.legs = [(self.cfg["pad"][0], self.cfg["pad"][1], SEARCH_ALTITUDE,
                                  TRANSIT_SPEED, False)]
                    self.event("TAKEOFF", f"battery={self.battery.percent:.1f}")
                self.log_flight(now)
                continue

            airborne = self.state in ("TAKEOFF", "WORK", "WAIT_WORK", "RETURN", "LAND")
            if airborne and f.is_upset():
                f.stop_motors()
                self.state = "CRASHED"
                self.event("CRASHED", f"xy=({f.x:.2f}, {f.y:.2f}); altitude={f.altitude:.2f}; "
                                      f"roll={f.roll:.2f}; pitch={f.pitch:.2f}")
                continue
            if self.state == "CRASHED":
                f.stop_motors()
                continue
            if airborne and self.last_xy is not None:
                self.battery.drain(self.dt, math.hypot(f.x - self.last_xy[0], f.y - self.last_xy[1]))
            self.last_xy = (f.x, f.y)

            if now >= self.next_message_time:
                self.next_message_time = now + MESSAGE_INTERVAL
                self.exchange_messages(now)

            if (self.state in ("WORK", "WAIT_WORK") and f.altitude > 2.0
                    and self.battery.must_return(self.distance_home())):
                self.hand_over_and_return(now)

            if airborne and self.avoid_conflict():
                self.log_flight(now)
                continue

            if self.state == "TAKEOFF":
                x, y, altitude, speed, _ = self.legs[0]
                if self.goto(x, y, altitude, speed):
                    self.legs = []
                    self.state = "WORK"
            elif self.state == "WORK":
                if self.arrival_blocked():
                    self.hold("another drone is climbing or landing at the vehicle")
                else:
                    self.holding = False
                    self.step_work(now)
            elif self.state == "WAIT_WORK":
                self.goto(f.x, f.y, f.target_altitude, 0.0)
                if now >= self.request_deadline:
                    self.state = "WORK"            # try again or go home
            elif self.state == "RETURN":
                if not self.legs:                   # above the own pad
                    if self.landing_clear():
                        self.holding = False
                        self.state = "LAND"
                        self.event("LANDING_STARTED", f"battery={self.battery.percent:.1f}")
                    else:
                        self.hold("waiting above the pad until the pad area is clear")
                    self.log_flight(now)
                    continue
                x, y, altitude, speed, _ = self.legs[0]
                if self.arrival_blocked():
                    self.hold("another drone is climbing or landing at the vehicle")
                elif self.goto(x, y, altitude, speed):
                    self.holding = False
                    self.legs.pop(0)
            elif self.state == "LAND":
                self.step_land(now)
            elif self.state == "SWAP":
                self.step_swap(now)
            else:                                   # DONE
                f.stop_motors()

            self.log_flight(now)


SarDrone().run()
