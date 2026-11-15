"""Mission monitoring dashboard for the SAR drone swarm.

Starts a small local web server and opens the dashboard in the browser.
The page shows, for the running simulation or for any finished experiment:

  - the search area with the zone of each drone and the area already searched
  - the position, state and battery of every drone
  - every victim alert with its position, confidence and the camera image,
    or, for a person found by the phone signal, a signal icon
  - the GPS position of every alert with a Google Maps link, once the
    incident location (the real place of the centre of the search area) is set
  - the mission log

"Live" reads the log files that the drones are writing now, so it follows a
Webots run while it is running. Finished runs from run_experiments.py can be
replayed with the time slider.

Usage (from C:\\FYP_Drone_Swarm):
    venv\\Scripts\\python webots_simulation\\mission_dashboard.py
Then keep the window open; close it with Ctrl+C.
"""

import csv
import json
import math
import ntpath
import re
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent
LIVE_LOGS = ROOT / "results" / "mission_logs" / "sar_vehicle_random_victims"
LOCATION_FILE = ROOT / "runtime" / "incident_location.json"
EXPERIMENTS = ROOT / "results" / "experiments"
PORT = 8050
AREA = 100.0                  # side of the square search area (m)
SEARCH_ALTITUDE = 10.0
DRONES = ["sar_drone_1", "sar_drone_2", "sar_drone_3"]
STATES = ["WAIT_CONFIG", "CLEARANCE", "TAKEOFF", "WORK", "WAIT_WORK", "RETURN", "LAND", "SWAP", "DONE", "CRASHED"]
MATCH_RADIUS = 3.0


def read_rows(path):
    """Rows of a CSV file. The last line may be half written while Webots runs."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return [row for row in csv.DictReader(file) if None not in row.values()]


def number(text, default=0.0):
    """Convert text to a float, or return the default if it is not a number."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return default


def list_runs():
    """List the live simulation and every saved experiment run for the run selector."""
    runs = [{"id": "live", "label": "Live simulation"}]
    for folder in sorted(EXPERIMENTS.glob("*/seed_*"), reverse=True):
        if not (folder / "mission_logs").is_dir():
            continue
        try:
            stamp = datetime.strptime(folder.parent.name[:13], "%Y%m%d_%H%M").strftime("%d %b %H:%M")
        except ValueError:
            stamp = folder.parent.name
        night = ", night" if folder.parent.name.endswith("night") else ""
        runs.append({"id": f"{folder.parent.name}/{folder.name}",
                     "label": f"Seed {folder.name[5:]}  ({stamp}{night})"})
    return runs


def log_folder(run_id):
    """Folder of the mission logs for a run id, or None if the id is unknown."""
    if run_id == "live":
        return LIVE_LOGS
    if run_id in {r["id"] for r in list_runs()}:
        return EXPERIMENTS / run_id / "mission_logs"
    return None


def lane_geometry(events):
    """Lane id -> (y, x_start, x_end) from the TASK_STARTED events of one drone."""
    lanes = {}
    for e in events:
        if e["event"] != "TASK_STARTED":
            continue
        match = re.search(r"task=([\w-]+); y=([-\d.]+); x=([-\d.]+)->([-\d.]+)", e["details"])
        if match:
            lanes[match.group(1)] = tuple(float(v) for v in match.groups()[1:])
    return lanes


def load_mission(folder):
    """Read the logs of one mission and build the data shown on the dashboard
    (drone tracks, lanes, batteries, events and alerts).
    """
    footprint = [12.86, 7.24]
    drones, events = [], []
    for name in DRONES:
        drone_events = read_rows(folder / f"{name}_events.csv")
        events += [{"t": number(e["time_s"]), "drone": e["drone"], "event": e["event"],
                    "details": e["details"]} for e in drone_events if not e["event"].startswith("TASK_")]
        for e in drone_events:
            match = re.search(r"footprint_m=([\d.]+)x([\d.]+)", e["details"])
            if e["event"] == "MISSION_PLANNED" and match:
                footprint = [float(match.group(1)), float(match.group(2))]
        lanes = lane_geometry(drone_events)

        track = []
        for r in read_rows(folder / f"{name}_flight.csv"):
            x, y, altitude = number(r["x_m"]), number(r["y_m"]), number(r["altitude_m"])
            lane = lanes.get(r["task"])
            sweeping = (r["state"] == "WORK" and lane is not None and altitude > SEARCH_ALTITUDE - 2
                        and abs(y - lane[0]) < 0.8 and min(lane[1:]) - 0.5 <= x <= max(lane[1:]) + 0.5)
            track.append([number(r["time_s"]), round(x, 2), round(y, 2), round(altitude, 2),
                          STATES.index(r["state"]) if r["state"] in STATES else 0,
                          round(number(r["battery_percent"]), 1), r["task"],
                          round(lane[0], 2) if sweeping else None])
        drones.append({"name": name.replace("sar_drone_", "SAR Drone "), "track": track})
    events.sort(key=lambda e: e["t"])

    alerts = [{"n": int(number(a["alert_number"])), "t": number(a["simulation_time_s"]),
               "drone": a["reporting_drone"], "x": number(a["estimated_x_m"]),
               "y": number(a["estimated_y_m"]), "conf": number(a["confidence"]),
               "image": ntpath.basename(a["evidence_image"]),
               "phone": a["source"].startswith("PHONE"), "thermal": a["source"].startswith("THERMAL"),
               "confirmed": False}
              for a in read_rows(folder / "rescue_team_alerts.csv")]
    # Phones located close to an existing alert confirm it ("confirms alert #3")
    for e in read_rows(folder / "phone_estimates.csv"):
        match = re.search(r"confirms alert #(\d+)", e["result"])
        if match:
            for a in alerts:
                if a["n"] == int(match.group(1)):
                    a["confirmed"] = True

    victims, seed = [], None
    truth_file = folder / "victim_ground_truth_EVALUATION_ONLY.json"
    if truth_file.exists():
        try:
            truth = json.loads(truth_file.read_text(encoding="utf-8"))
            seed = truth.get("random_seed")
            victims = [{"name": v["victim"], "kind": v["visibility"], "x": v["x_m"], "y": v["y_m"]}
                       for v in truth["victims"]]
        except (json.JSONDecodeError, KeyError):
            pass
    for v in victims:
        near = [a for a in alerts if math.hypot(a["x"] - v["x"], a["y"] - v["y"]) <= MATCH_RADIUS]
        v["found"] = min(a["t"] for a in near) if near else None

    return {"seed": seed, "area": AREA, "footprint": footprint, "drones": drones,
            "alerts": alerts, "events": events, "victims": victims}


COORDINATE_PATTERNS = [
    r"!3d(-?\d+\.\d+)!4d(-?\d+\.\d+)",                 # pinned place in a Google Maps link
    r"(?:q|query|ll)=(-?\d+\.\d+),\s*(-?\d+\.\d+)",
    r"@(-?\d+\.\d+),(-?\d+\.\d+)",                      # centre of the map view
    r"^\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*$",
]


def expand_short_link(url):
    """Follow a maps.app.goo.gl share link to the full Google Maps address."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        """URL handler that refuses redirects (the place search must not be redirected)."""
        def redirect_request(self, *args):
            """Refuse every redirect."""
            return None

    opener = urllib.request.build_opener(NoRedirect)
    for _ in range(3):
        host = urlparse(url).hostname or ""
        if not (host.endswith("goo.gl") or ".google." in host):
            break
        try:
            opener.open(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=8)
            break
        except urllib.error.HTTPError as error:
            if error.code not in (301, 302, 303, 307, 308) or "Location" not in error.headers:
                break
            url = error.headers["Location"]
        except OSError:
            break
    return urllib.parse.unquote(url)


def parse_location(text):
    """Latitude and longitude from "lat, lon" or from a Google Maps link."""
    text = text.strip()
    if re.match(r"https?://(maps\.app\.)?goo\.gl/", text):
        text = expand_short_link(text)
    for pattern in COORDINATE_PATTERNS:
        match = re.search(pattern, text)
        if match:
            lat, lon = float(match.group(1)), float(match.group(2))
            if -85 <= lat <= 85 and -180 <= lon <= 180:
                return {"lat": lat, "lon": lon}
    return None


def search_place(name):
    """Places that match a name, from OpenStreetMap (Nominatim). Needs internet."""
    query = urllib.parse.urlencode({"q": name, "format": "jsonv2", "limit": 6, "accept-language": "en"})
    request = urllib.request.Request(f"https://nominatim.openstreetmap.org/search?{query}",
                                     headers={"User-Agent": "SAR-drone-swarm-thesis-dashboard/1.0"})
    with urllib.request.urlopen(request, timeout=10) as response:
        places = json.loads(response.read().decode("utf-8"))
    return [{"name": p["display_name"], "lat": float(p["lat"]), "lon": float(p["lon"])} for p in places]


class Handler(BaseHTTPRequestHandler):
    """Web server of the dashboard: serves the page and its JSON API."""
    def do_GET(self):
        """Answer a GET request: the page itself or one of the /api/... endpoints."""
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/":
            self.reply(PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif url.path == "/api/location":
            text = LOCATION_FILE.read_text(encoding="utf-8") if LOCATION_FILE.exists() else "{}"
            self.reply(text.encode(), "application/json")
        elif url.path == "/api/places":
            try:
                places = search_place(query.get("q", "")[:200])
            except (OSError, ValueError, KeyError):
                return self.send_error(502)
            self.reply(json.dumps(places).encode(), "application/json")
        elif url.path == "/api/runs":
            self.reply(json.dumps(list_runs()).encode(), "application/json")
        elif url.path == "/api/mission":
            folder = log_folder(query.get("run", "live"))
            if folder is None:
                return self.send_error(404)
            self.reply(json.dumps(load_mission(folder), separators=(",", ":")).encode(), "application/json")
        elif url.path == "/evidence":
            folder = log_folder(query.get("run", "live"))
            name = Path(query.get("file", "")).name
            image = None
            if folder and name.endswith(".jpg"):
                image = folder / ("thermal_evidence" if "_thermal_" in name else "rgb_evidence") / name
            if image is None or not image.exists():
                return self.send_error(404)
            self.reply(image.read_bytes(), "image/jpeg")
        else:
            self.send_error(404)

    def do_POST(self):
        """Save the incident location: the real place of the centre of the search area."""
        if urlparse(self.path).path != "/api/location":
            return self.send_error(404)
        try:
            data = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            location = parse_location(str(data["text"]))
        except (ValueError, KeyError, TypeError):
            return self.send_error(400)
        if location is None:
            return self.send_error(400)
        if data.get("name"):
            location["name"] = str(data["name"])[:200]
        LOCATION_FILE.parent.mkdir(parents=True, exist_ok=True)
        LOCATION_FILE.write_text(json.dumps(location), encoding="utf-8")
        self.reply(json.dumps(location).encode(), "application/json")

    def reply(self, body, content_type):
        """Send a successful response with the given body and content type."""
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        """Silence the default per-request console log."""
        pass


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SAR Swarm Mission Monitor</title>
<style>
:root { --bg:#0a1120; --panel:#111b2e; --panel2:#16223a; --line:#24324d; --ink:#e7edf7; --quiet:#8b9bb6;
        --d0:#3b82f6; --d1:#22c55e; --d2:#f59e0b; --alert:#ef4444; --good:#22c55e; --warn:#f59e0b; --bad:#ef4444; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 "Segoe UI", system-ui, sans-serif; }
header { display:flex; align-items:center; gap:14px; padding:12px 20px; border-bottom:1px solid var(--line); background:var(--panel); flex-wrap:wrap; }
header h1 { font-size:17px; margin:0; font-weight:600; }
.badge { padding:2px 10px; border-radius:999px; font-size:12px; font-weight:600; letter-spacing:.04em; }
.live { background:rgba(239,68,68,.15); color:#fca5a5; }
.live::before { content:""; display:inline-block; width:7px; height:7px; border-radius:50%; background:var(--alert); margin-right:6px; animation:pulse 1.2s infinite; }
.replay { background:rgba(59,130,246,.15); color:#93c5fd; }
@keyframes pulse { 50% { opacity:.25; } }
header .spacer { flex:1; }
select, button { font:inherit; color:var(--ink); background:var(--panel2); border:1px solid var(--line); border-radius:6px; padding:5px 10px; }
button { cursor:pointer; }
#clock { font-variant-numeric:tabular-nums; color:var(--quiet); }
main { padding:16px 20px 24px; display:grid; gap:14px; }
.kpis { display:grid; grid-template-columns:repeat(5, 1fr); gap:12px; }
.kpi { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; display:flex; gap:12px; align-items:center; }
.kpi .ico { width:36px; height:36px; border-radius:9px; display:grid; place-items:center; flex:none; }
.kpi .v { font-size:22px; font-weight:600; font-variant-numeric:tabular-nums; }
.kpi .l { color:var(--quiet); font-size:12px; }
.grid { display:grid; grid-template-columns:minmax(0, 1.55fr) minmax(320px, 1fr); gap:14px; }
.panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px; min-width:0; }
.panel h2 { font-size:14px; margin:0 0 10px; font-weight:600; display:flex; justify-content:space-between; align-items:center; }
.panel h2 small { color:var(--quiet); font-weight:400; }
#map { width:100%; height:auto; display:block; background:#0d1628; border-radius:8px; }
.maplegend { display:flex; flex-wrap:wrap; gap:14px; color:var(--quiet); font-size:12px; margin-top:8px; }
.maplegend i { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:5px; vertical-align:-1px; }
.timebar { display:flex; gap:10px; align-items:center; margin-top:10px; }
.timebar input { flex:1; accent-color:var(--d0); }
.side { display:grid; gap:14px; align-content:start; }
.drone { display:grid; grid-template-columns:auto 1fr auto; gap:4px 10px; align-items:center; padding:10px 0; border-bottom:1px solid var(--line); }
.drone:last-child { border-bottom:0; }
.drone .dot { width:10px; height:10px; border-radius:50%; }
.drone .name { font-weight:600; }
.drone .meta { grid-column:2 / 4; color:var(--quiet); font-size:12px; font-variant-numeric:tabular-nums; }
.state { font-size:12px; font-weight:600; padding:2px 9px; border-radius:6px; }
.bar { grid-column:2 / 4; height:7px; border-radius:4px; background:var(--panel2); overflow:hidden; }
.bar div { height:100%; border-radius:4px; }
.alerts { display:grid; gap:8px; max-height:360px; overflow-y:auto; }
.alert { display:grid; grid-template-columns:120px 1fr; gap:10px; padding:8px; border-radius:8px; background:var(--panel2); cursor:pointer; border:1px solid transparent; }
.alert:hover, .alert.sel { border-color:var(--alert); }
.alert img { width:120px; height:68px; object-fit:cover; border-radius:5px; background:#000; }
.alert b { color:#fca5a5; }
.phoneicon { width:120px; height:68px; border-radius:5px; background:#1e1b3a; display:grid; place-items:center; }
.ok { color:#86efac; }
#mphone { height:220px; border-radius:8px; background:#1e1b3a; place-items:center; }
#mphone:not([hidden]) { display:grid; }
#mimg[hidden] { display:none; }
.alert .m { color:var(--quiet); font-size:12px; font-variant-numeric:tabular-nums; }
.gps { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin-top:4px; font-size:12px; font-variant-numeric:tabular-nums; }
.gps a { color:#93c5fd; font-weight:600; text-decoration:none; }
.gps a:hover { text-decoration:underline; }
.gps .copy { padding:1px 8px; font-size:12px; }
#mgps .gps { font-size:13.5px; margin-top:8px; }
.places { display:grid; gap:6px; max-height:260px; overflow-y:auto; }
.places button { text-align:left; padding:8px 10px; }
.places button:hover { border-color:var(--d0); }
.places small { display:block; color:var(--quiet); font-size:12px; margin-top:2px; }
#placebtn { max-width:440px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
#allbtn { padding:2px 10px; font-size:12px; margin-left:8px; }
.banner { display:flex; align-items:center; gap:14px; flex-wrap:wrap; padding:10px 14px; border-radius:10px;
          background:rgba(34,197,94,.12); border:1px solid rgba(34,197,94,.4); color:#bbf7d0; font-weight:600; }
.banner[hidden] { display:none; }
.banner span::before { content:"\2713"; margin-right:8px; }
.btnlink { color:#fff; background:var(--d0); border-radius:6px; padding:5px 12px; text-decoration:none; }
.btnlink[aria-disabled="true"] { opacity:.4; pointer-events:none; }
.leaflet-popup-content { font:13px/1.45 "Segoe UI", system-ui, sans-serif; }
.pin { background:var(--alert); color:#fff; border:2px solid #fff; border-radius:50%; width:26px; height:26px; display:grid; place-items:center; font-weight:700; font-size:13px; box-shadow:0 1px 4px rgba(0,0,0,.5); }
.empty { color:var(--quiet); font-size:13px; padding:6px 0; }
.log { max-height:220px; overflow-y:auto; font-size:12.5px; font-variant-numeric:tabular-nums; }
.log div { padding:4px 0; border-bottom:1px solid var(--line); }
.log span { display:inline-block; width:60px; color:var(--quiet); }
.check { color:var(--quiet); font-size:12px; display:flex; align-items:center; gap:6px; }
.modal { position:fixed; inset:0; background:rgba(0,0,0,.7); display:none; place-items:center; padding:20px; z-index:10; }
.modal.open { display:grid; }
.modal .box { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:14px; max-width:960px; width:100%; }
.modal img { width:100%; border-radius:8px; display:block; }
.modal .row { display:flex; justify-content:space-between; align-items:center; margin-bottom:10px; gap:10px; }
@media (max-width: 1050px) { .grid { grid-template-columns:1fr; } .kpis { grid-template-columns:repeat(2, 1fr); } }
</style>
</head>
<body>
<header>
  <h1>SAR Drone Swarm &middot; Mission Monitor</h1>
  <span id="mode" class="badge live">LIVE</span>
  <span id="clock"></span>
  <span class="spacer"></span>
  <button id="placebtn" title="Real location of the centre of the search area">Incident location: <span id="place">not set</span></button>
  <label class="check"><input type="checkbox" id="truth"> Ground truth (evaluation only)</label>
  <select id="run"></select>
</header>
<main>
  <section id="banner" class="banner" hidden><span id="bannertext"></span><button id="newmission" hidden>Show new mission</button></section>
  <section class="kpis" id="kpis"></section>
  <section class="grid">
    <div class="panel">
      <h2>Search area <small id="maptitle"></small></h2>
      <svg id="map" viewBox="-58 -58 116 116"></svg>
      <div class="timebar" id="timebar"><button id="play">Play</button><input id="time" type="range" min="0" max="0" step="1" value="0">
        <select id="speed"><option value="5">5x</option><option value="10" selected>10x</option><option value="30">30x</option></select></div>
      <div class="maplegend">
        <span><i style="background:var(--d0)"></i>Drone 1</span><span><i style="background:var(--d1)"></i>Drone 2</span><span><i style="background:var(--d2)"></i>Drone 3</span>
        <span><i style="background:rgba(148,163,184,.35)"></i>Searched area</span><span><i style="background:var(--alert)"></i>Detected person (camera)</span><span><i style="background:#8b5cf6"></i>Phone signal</span>
        <span id="truthlegend" hidden><i style="background:#fff;border-radius:50%"></i>True victim position</span>
      </div>
    </div>
    <div class="side">
      <div class="panel"><h2>Drone status</h2><div id="drones"></div></div>
      <div class="panel"><h2>Detected persons <span><small id="alertcount"></small> <button id="allbtn">All on map</button></span></h2><div class="alerts" id="alerts"></div></div>
    </div>
  </section>
  <section class="panel"><h2>Mission log</h2><div class="log" id="log"></div></section>
</main>
<div class="modal" id="modal"><div class="box">
  <div class="row"><strong id="mtitle"></strong><button id="mclose">Close</button></div>
  <img id="mimg" alt="Camera image of the detection">
  <div id="mphone" hidden><svg width="90" height="90" viewBox="0 0 24 24" fill="none" stroke="#c4b5fd" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><rect x="7" y="3" width="10" height="18" rx="2"/><path d="M11 18h2"/><path d="M19.5 7.5a6 6 0 0 1 0 6M21.5 5.5a9 9 0 0 1 0 10"/></svg></div>
  <div class="row" style="margin:10px 0 0"><span id="minfo" style="color:var(--quiet)"></span></div>
  <div id="mgps"></div>
</div></div>
<div class="modal" id="lmodal"><div class="box" style="max-width:560px">
  <div class="row"><strong>Incident location</strong></div>
  <p style="color:var(--quiet);margin:0 0 10px">Where did the flood, earthquake or accident happen? Type the name of the area in English
    and pick it from the list. Coordinates ("lat, lon") or a Google Maps link also work.</p>
  <input id="lin" placeholder="e.g. Al Khaburah, Oman" style="width:100%;font:inherit;color:var(--ink);background:var(--panel2);border:1px solid var(--line);border-radius:6px;padding:8px 10px">
  <div id="lerr" style="color:#fca5a5;font-size:12.5px;min-height:18px;margin-top:6px"></div>
  <div id="places" class="places"></div>
  <div class="row" style="justify-content:flex-end;margin:6px 0 0"><button id="lcancel">Cancel</button><button id="lsave" style="background:var(--d0);border-color:var(--d0)">Search</button></div>
</div></div>
<div class="modal" id="amodal"><div class="box" style="max-width:1100px">
  <div class="row"><strong id="atitle">All detected persons</strong>
    <span style="display:flex;gap:8px;flex-wrap:wrap"><a id="aroute" class="btnlink" target="_blank" rel="noopener">Rescue route in Google Maps</a>
    <button id="akml">Download KML</button><button id="aclose">Close</button></span></div>
  <div id="amap" style="height:min(68vh,620px);border-radius:8px;background:#0d1628"></div>
  <div id="ainfo" style="color:var(--quiet);font-size:12.5px;margin-top:8px"></div>
</div></div>
<script>
const COLORS = ['var(--d0)', 'var(--d1)', 'var(--d2)'];
const STATES = ['WAIT_CONFIG','CLEARANCE','TAKEOFF','WORK','WAIT_WORK','RETURN','LAND','SWAP','DONE','CRASHED'];
const NS = 'http://www.w3.org/2000/svg';
const $ = id => document.getElementById(id);
const svg = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };

let mission = null, runId = 'live', t = 0, playing = null, selectedAlert = null;

function stateLabel(row) {
  const s = STATES[row[4]];
  if (s === 'WORK') return row[7] !== null ? ['Searching', 'var(--good)'] : ['Flying to lane', '#60a5fa'];
  return {WAIT_CONFIG:['On pad','var(--quiet)'], CLEARANCE:['Waiting to take off','var(--quiet)'], TAKEOFF:['Taking off','#60a5fa'],
          WAIT_WORK:['Waiting for work','var(--quiet)'], RETURN:['Returning','var(--warn)'], LAND:['Landing','var(--warn)'],
          SWAP:['Battery swap','#c084fc'], DONE:['Landed, done','var(--quiet)'], CRASHED:['CRASHED','var(--bad)']}[s] || [s, 'var(--quiet)'];
}

function rowAt(track, time) {
  let lo = 0, hi = track.length - 1;
  if (hi < 0) return null;
  if (track[0][0] > time) return track[0];
  while (lo < hi) { const mid = (lo + hi + 1) >> 1; if (track[mid][0] <= time) lo = mid; else hi = mid - 1; }
  return track[lo];
}

function endTime() { return Math.max(0, ...mission.drones.map(d => d.track.length ? d.track.at(-1)[0] : 0)); }

// Searched area: the camera footprint swept along every lane, drawn on a hidden 0.5 m grid
function searched(time) {
  const half = mission.area / 2, [across, along] = mission.footprint, swept = {};
  mission.drones.forEach((d, i) => {
    for (let k = 1; k < d.track.length && d.track[k][0] <= time; k++) {
      const a = d.track[k - 1], b = d.track[k];
      if (a[7] === null || b[7] === null || a[7] !== b[7]) continue;
      const key = i + ':' + b[7], s = swept[key] || (swept[key] = [i, b[7], Infinity, -Infinity]);
      s[2] = Math.min(s[2], a[1], b[1]);
      s[3] = Math.max(s[3], a[1], b[1]);
    }
  });
  const rects = Object.values(swept).map(([i, y, x1, x2]) => [i, x1 - along / 2, y - across / 2, x2 - x1 + along, across]);
  const n = mission.area * 2, canvas = searched.canvas || (searched.canvas = document.createElement('canvas'));
  canvas.width = canvas.height = n;
  const ctx = canvas.getContext('2d', {willReadFrequently: true});
  ctx.fillStyle = '#fff';
  rects.forEach(r => ctx.fillRect((r[1] + half) * 2, (r[2] + half) * 2, r[3] * 2, r[4] * 2));
  const data = ctx.getImageData(0, 0, n, n).data;
  let covered = 0;
  for (let p = 3; p < data.length; p += 4) if (data[p] > 0) covered++;
  return {rects, percent: 100 * covered / (n * n)};
}

function drawMap(time, cover) {
  const map = $('map'), half = mission.area / 2;
  map.innerHTML = '';
  const g = svg('g', {transform: 'scale(1,-1)'}, map);
  const clip = svg('clipPath', {id: 'area'}, svg('defs', {}, map));
  svg('rect', {x: -half, y: -half, width: mission.area, height: mission.area}, clip);
  const w = mission.area / 3;
  [0, 1, 2].forEach(i => svg('rect', {x: -half + i * w, y: -half, width: w, height: mission.area, fill: COLORS[i], 'fill-opacity': .07}, g));
  for (let v = -half + 10; v < half; v += 10) {
    svg('line', {x1: v, y1: -half, x2: v, y2: half, stroke: '#1d2a44', 'stroke-width': .2}, g);
    svg('line', {x1: -half, y1: v, x2: half, y2: v, stroke: '#1d2a44', 'stroke-width': .2}, g);
  }
  const swath = svg('g', {'clip-path': 'url(#area)'}, g);
  cover.rects.forEach(r => svg('rect', {x: r[1], y: r[2], width: r[3], height: r[4], fill: COLORS[r[0]], 'fill-opacity': .13}, swath));
  [1, 2].forEach(i => svg('line', {x1: -half + i * w, y1: -half, x2: -half + i * w, y2: half, stroke: '#3a4a6b', 'stroke-width': .35, 'stroke-dasharray': '1.5 1.2'}, g));
  svg('rect', {x: -half, y: -half, width: mission.area, height: mission.area, fill: 'none', stroke: '#4b5d82', 'stroke-width': .5}, g);

  svg('rect', {x: -3, y: -2.4, width: 6, height: 4, rx: .6, fill: '#334155', stroke: '#94a3b8', 'stroke-width': .3}, g);
  [-4.5, 0, 4.5].forEach((x, i) => svg('rect', {x: x - 1.1, y: -6.5, width: 2.2, height: 2.2, fill: 'none', stroke: COLORS[i], 'stroke-width': .4}, g));

  mission.drones.forEach((d, i) => {
    let seg = [];
    const flush = () => { if (seg.length > 1) svg('polyline', {points: seg.join(' '), fill: 'none', stroke: COLORS[i], 'stroke-width': .35, 'stroke-opacity': .8, 'stroke-linejoin': 'round'}, g); seg = []; };
    for (const p of d.track) { if (p[0] > time) break; if (p[3] > .5) seg.push(p[1] + ',' + p[2]); else flush(); }
    flush();
  });

  if ($('truth').checked) mission.victims.forEach(v => {
    svg('circle', {cx: v.x, cy: v.y, r: 1.1, fill: v.found !== null && v.found <= time ? '#fff' : 'none', stroke: '#fff', 'stroke-width': .35}, g);
    const label = svg('text', {x: v.x + 1.6, y: -v.y + .8, 'font-size': 2.4, fill: '#cbd5e1', transform: 'scale(1,-1)'}, g);
    label.textContent = v.kind.toLowerCase();
  });

  mission.alerts.filter(a => a.t <= time).forEach(a => {
    const pin = svg('g', {transform: `translate(${a.x},${a.y})`, style: 'cursor:pointer'}, g);
    if (selectedAlert === a.n) svg('circle', {r: 4, fill: 'none', stroke: 'var(--alert)', 'stroke-width': .5}, pin);
    svg('circle', {r: 2.3, fill: a.phone ? '#8b5cf6' : 'var(--alert)', stroke: '#fff', 'stroke-width': .4}, pin);
    const num = svg('text', {x: 0, y: .9, 'font-size': 2.5, 'font-weight': 700, 'text-anchor': 'middle', fill: '#fff', transform: 'scale(1,-1)'}, pin);
    num.textContent = a.n;
    pin.onclick = () => openAlert(a);
  });

  mission.drones.forEach((d, i) => {
    const p = rowAt(d.track, time);
    if (!p) return;
    const icon = svg('g', {transform: `translate(${p[1]},${p[2]})`}, g);
    [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach(([x, y]) => {
      svg('line', {x1: 0, y1: 0, x2: x * 1.4, y2: y * 1.4, stroke: COLORS[i], 'stroke-width': .5}, icon);
      svg('circle', {cx: x * 1.5, cy: y * 1.5, r: .85, fill: '#0d1628', stroke: COLORS[i], 'stroke-width': .4}, icon);
    });
    svg('circle', {r: .9, fill: COLORS[i]}, icon);
  });
  const tick = (x, y, text, anchor) => { const e = svg('text', {x, y, 'font-size': 2.6, fill: '#64748b', 'text-anchor': anchor}, map); e.textContent = text; };
  [-half, 0, half].forEach(v => { tick(v, half + 4.5, `${v} m`, 'middle'); tick(-half - 1.5, -v + 1, `${v}`, 'end'); });
}

function kpis(time, cover) {
  const rows = mission.drones.map(d => rowAt(d.track, time)).filter(Boolean);
  const flying = rows.filter(r => r[3] > .5).length;
  const battery = rows.length ? rows.reduce((s, r) => s + r[5], 0) / rows.length : 0;
  const alerts = mission.alerts.filter(a => a.t <= time).length;
  const icon = (color, path) => `<div class="ico" style="background:color-mix(in srgb, ${color} 18%, transparent)"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${path}</svg></div>`;
  const items = [
    [icon('var(--d0)', '<circle cx="6" cy="6" r="3"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><circle cx="18" cy="18" r="3"/><path d="M8 8l8 8M16 8l-8 8"/>'), `${flying} / ${mission.drones.length}`, 'Drones in the air'],
    [icon('var(--alert)', '<path d="M12 21s-7-6.2-7-11a7 7 0 0 1 14 0c0 4.8-7 11-7 11z"/><circle cx="12" cy="10" r="2.5"/>'), alerts, 'Persons detected'],
    [icon('var(--good)', '<rect x="3" y="7" width="16" height="10" rx="2"/><path d="M21 11v2"/><path d="M6 10v4M9 10v4"/>'), battery.toFixed(0) + ' %', 'Average battery'],
    [icon('var(--warn)', '<rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 12h18M12 3v18"/>'), cover.percent.toFixed(1) + ' %', 'Area searched'],
    [icon('#c084fc', '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>'), `${Math.floor(time / 60)}:${String(Math.floor(time % 60)).padStart(2, '0')}`, 'Mission time (min:s)'],
  ];
  $('kpis').innerHTML = items.map(([ico, v, l]) => `<div class="kpi">${ico}<div><div class="v">${v}</div><div class="l">${l}</div></div></div>`).join('');
}

function droneCards(time) {
  $('drones').innerHTML = mission.drones.map((d, i) => {
    const p = rowAt(d.track, time);
    if (!p) return `<div class="drone"><span class="dot" style="background:${COLORS[i]}"></span><span class="name">${d.name}</span><span class="state">no data</span></div>`;
    const [label, color] = stateLabel(p);
    const level = p[5] > 50 ? 'var(--good)' : p[5] > 25 ? 'var(--warn)' : 'var(--bad)';
    const lane = p[6] ? ` &middot; lane ${p[6]}` : '';
    return `<div class="drone"><span class="dot" style="background:${COLORS[i]}"></span><span class="name">${d.name}</span>
      <span class="state" style="color:${color};background:color-mix(in srgb, ${color} 15%, transparent)">${label}</span>
      <span class="bar"><div style="width:${p[5]}%;background:${level}"></div></span>
      <span class="meta">Battery ${p[5].toFixed(0)} % &middot; position (${p[1].toFixed(1)}, ${p[2].toFixed(1)}) m &middot; altitude ${p[3].toFixed(1)} m${lane}</span></div>`;
  }).join('');
}

const PHONE_ICON = `<div class="phoneicon"><svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="#c4b5fd" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><rect x="7" y="3" width="10" height="18" rx="2"/><path d="M11 18h2"/><path d="M19.5 7.5a6 6 0 0 1 0 6M21.5 5.5a9 9 0 0 1 0 10"/></svg></div>`;

function alertList(time) {
  const list = mission.alerts.filter(a => a.t <= time).sort((a, b) => b.t - a.t);
  $('alertcount').textContent = list.length ? `${list.length} alert${list.length > 1 ? 's' : ''}` : '';
  const html = list.map(a => `<div class="alert${selectedAlert === a.n ? ' sel' : ''}" data-n="${a.n}">
      ${a.phone ? PHONE_ICON : `<img src="/evidence?run=${encodeURIComponent(runId)}&file=${encodeURIComponent(a.image)}" alt="" loading="lazy">`}
      <div><b>Alert ${a.n}: ${a.phone ? 'phone signal, possibly buried' : 'possible person'}</b><div class="m">${a.phone ? 'located by the vehicle' : a.drone} &middot; at ${Math.round(a.t)} s</div>
      <div class="m">Position (${a.x.toFixed(1)}, ${a.y.toFixed(1)}) m &middot; ${a.phone ? 'phone signal' : a.thermal ? 'thermal camera, warm body' : `confidence ${(a.conf * 100).toFixed(0)} %`}${a.confirmed ? ' &middot; <span class="ok">confirmed by phone</span>' : ''}</div>
      ${gpsLinks(a)}</div></div>`).join('');
  const box = $('alerts');
  if (box.dataset.html !== html) {
    box.dataset.html = html;
    box.innerHTML = html || '<div class="empty">No person detected yet.</div>';
    box.querySelectorAll('.alert').forEach(el => el.onclick = () => openAlert(mission.alerts.find(a => a.n === Number(el.dataset.n))));
    wireGpsLinks(box);
  }
}

const EVENT_TEXT = {
  MISSION_PLANNED: e => 'mission planned: ' + (e.details.match(/lanes=\d+/) || [''])[0].replace('=', ' '),
  TAKEOFF: () => 'took off', LOW_BATTERY: e => 'low battery, ' + e.details, TASKS_TRANSFERRED: e => 'handed its lanes over (' + e.details + ')',
  TASKS_ACCEPTED: e => 'accepted lanes (' + e.details + ')', TASKS_DONATED: e => 'gave lanes back (' + e.details + ')',
  WORK_REQUESTED: () => 'asked for work', HOLDING: () => 'holding: another drone is at the vehicle',
  LANDING_STARTED: () => 'landing', LANDED: () => 'landed', BATTERY_SWAP_STARTED: () => 'battery swap started',
  BATTERY_SWAPPED_SIMULATED: () => 'battery swapped, back to work', NO_WORK_LEFT: () => 'all lanes done, returning',
  MISSION_FINISHED: () => 'mission finished', COLLISION_AVOIDANCE: e => 'collision avoidance ' + e.details, CRASHED: () => 'CRASHED'};

function missionLog(time) {
  const rows = mission.events.filter(e => e.t <= time).map(e => ({t: e.t, html: `<b>${e.drone}</b> ${(EVENT_TEXT[e.event] || (() => e.event.toLowerCase()))(e)}`}))
    .concat(mission.alerts.filter(a => a.t <= time).map(a => ({t: a.t, html: `${a.phone ? `<b>Rescue vehicle</b> <span style="color:#c4b5fd;width:auto">located a phone signal at (${a.x.toFixed(1)}, ${a.y.toFixed(1)}) m</span>` : `<b>${a.drone}</b> <span style="color:#fca5a5;width:auto">detected a possible person at (${a.x.toFixed(1)}, ${a.y.toFixed(1)}) m</span>`}`})))
    .sort((a, b) => b.t - a.t);
  const html = rows.map(r => `<div><span>${Math.round(r.t)} s</span>${r.html}</div>`).join('');
  if ($('log').dataset.html !== html) { $('log').dataset.html = html; $('log').innerHTML = html || '<div class="empty">Waiting for the mission to start.</div>'; }
}

// The search area is placed on the map at the incident location: (0, 0) of the
// simulation is the centre of the area, x points east and y points north.
let incident = null;

function toGps(x, y) {
  const metresPerDegree = 111320;
  return [incident.lat + y / metresPerDegree,
          incident.lon + x / (metresPerDegree * Math.cos(incident.lat * Math.PI / 180))];
}

function gpsText(lat, lon) {
  return `${Math.abs(lat).toFixed(6)}° ${lat >= 0 ? 'N' : 'S'}, ${Math.abs(lon).toFixed(6)}° ${lon >= 0 ? 'E' : 'W'}`;
}

// ---- All detected persons on one real map (Leaflet + OpenStreetMap, needs internet)
let leafletMap = null;

function loadLeaflet() {
  if (window.L) return Promise.resolve();
  return new Promise((resolve, reject) => {
    const css = document.createElement('link');
    css.rel = 'stylesheet';
    css.href = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.css';
    document.head.appendChild(css);
    const script = document.createElement('script');
    script.src = 'https://unpkg.com/leaflet@1.9.4/dist/leaflet.js';
    script.onload = resolve;
    script.onerror = reject;
    document.head.appendChild(script);
  });
}

function shownAlerts() { return mission ? mission.alerts.filter(a => a.t <= t) : []; }

// Visiting order for the rescue team: start at the vehicle, always go to the nearest person left
function rescueOrder(alerts) {
  const left = alerts.slice(), order = [];
  let x = 0, y = -0.4;
  while (left.length) {
    left.sort((a, b) => Math.hypot(a.x - x, a.y - y) - Math.hypot(b.x - x, b.y - y));
    const next = left.shift();
    order.push(next);
    x = next.x; y = next.y;
  }
  return order;
}

async function openAllOnMap() {
  if (!incident) { $('placebtn').onclick(); $('lerr').textContent = 'Set the incident location first.'; return; }
  const alerts = shownAlerts();
  $('atitle').textContent = `All detected persons (${alerts.length})` + (incident.name ? ` · ${incident.name.split(',')[0]}` : '');
  $('amodal').classList.add('open');
  const order = rescueOrder(alerts).slice(0, 9).map(a => toGps(a.x, a.y).map(v => v.toFixed(6)).join(','));
  const route = $('aroute');
  if (order.length) {
    const start = toGps(0, -0.4).map(v => v.toFixed(6)).join(',');
    route.href = `https://www.google.com/maps/dir/?api=1&travelmode=walking&origin=${start}&destination=${order.at(-1)}` +
                 (order.length > 1 ? `&waypoints=${order.slice(0, -1).join('|')}` : '');
    route.removeAttribute('aria-disabled');
  } else {
    route.removeAttribute('href');
    route.setAttribute('aria-disabled', 'true');
  }
  try { await loadLeaflet(); } catch (e) { $('ainfo').textContent = 'The map needs an internet connection. The KML file still works.'; return; }

  if (leafletMap) leafletMap.remove();
  leafletMap = L.map('amap');
  const street = L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'});
  const satellite = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}', {maxZoom: 19, attribution: 'Imagery &copy; Esri'});
  satellite.addTo(leafletMap);
  L.control.layers({'Satellite': satellite, 'Street map': street}).addTo(leafletMap);

  const half = mission.area / 2;
  const area = L.polygon([[-half, -half], [half, -half], [half, half], [-half, half]].map(([x, y]) => toGps(x, y)),
    {color: '#facc15', weight: 2, fillOpacity: .05}).addTo(leafletMap).bindTooltip('Search area');
  L.circleMarker(toGps(0, -0.4), {radius: 7, color: '#fff', weight: 2, fillColor: '#3b82f6', fillOpacity: 1})
    .addTo(leafletMap).bindTooltip('Rescue vehicle');
  alerts.forEach(a => {
    const [lat, lon] = toGps(a.x, a.y);
    L.marker([lat, lon], {icon: L.divIcon({className: '', html: `<div class="pin">${a.n}</div>`, iconSize: [26, 26], iconAnchor: [13, 13]})})
      .addTo(leafletMap)
      .bindPopup(`<b>Person ${a.n}</b><br>${gpsText(lat, lon)}<br>${a.phone ? 'phone signal' : a.drone}, ${Math.round(a.t)} s${a.phone ? '' : `, confidence ${(a.conf * 100).toFixed(0)} %`}<br>` +
                 `<a href="https://www.google.com/maps/search/?api=1&query=${lat.toFixed(6)},${lon.toFixed(6)}" target="_blank" rel="noopener">Open in Google Maps</a>`);
  });
  leafletMap.fitBounds(area.getBounds(), {padding: [20, 20]});

  $('ainfo').textContent = alerts.length
    ? 'Click a number for its coordinates. The rescue route starts at the vehicle and visits the nearest person each time.'
    : 'No person detected yet.';
}

function downloadKml() {
  if (!incident) return;
  const half = mission.area / 2, point = (x, y) => { const [lat, lon] = toGps(x, y); return `${lon.toFixed(7)},${lat.toFixed(7)},0`; };
  const corners = [[-half, -half], [half, -half], [half, half], [-half, half], [-half, -half]].map(([x, y]) => point(x, y)).join(' ');
  const placemarks = shownAlerts().map(a => `
    <Placemark><name>Person ${a.n}</name><styleUrl>#person</styleUrl>
      <description>${a.phone ? `Phone signal located at ${a.t.toFixed(1)} s; possibly a person under debris` : `Detected by ${a.drone} at ${a.t.toFixed(1)} s, YOLOv8 confidence ${(a.conf * 100).toFixed(1)} %`}. Needs human verification.</description>
      <Point><coordinates>${point(a.x, a.y)}</coordinates></Point></Placemark>`).join('');
  const kml = `<?xml version="1.0" encoding="UTF-8"?>
<kml xmlns="http://www.opengis.net/kml/2.2"><Document>
  <name>SAR mission${incident.name ? ' - ' + incident.name.split(',')[0] : ''}${mission.seed !== null ? ' (seed ' + mission.seed + ')' : ''}</name>
  <Style id="person"><IconStyle><color>ff0000ff</color><scale>1.2</scale></IconStyle></Style>
  <Style id="area"><LineStyle><color>ff15ccfa</color><width>2</width></LineStyle><PolyStyle><color>1a15ccfa</color></PolyStyle></Style>
  <Placemark><name>Search area</name><styleUrl>#area</styleUrl><Polygon><outerBoundaryIs><LinearRing><coordinates>${corners}</coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark>
  <Placemark><name>Rescue vehicle</name><Point><coordinates>${point(0, -0.4)}</coordinates></Point></Placemark>${placemarks}
</Document></kml>`;
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([kml], {type: 'application/vnd.google-earth.kml+xml'}));
  link.download = `sar_mission${mission.seed !== null ? '_seed_' + mission.seed : ''}.kml`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}

function gpsLinks(a) {
  if (!incident) return '<div class="m">GPS: set the incident location first</div>';
  const [lat, lon] = toGps(a.x, a.y);
  const pair = `${lat.toFixed(6)},${lon.toFixed(6)}`;
  return `<div class="gps"><span>${gpsText(lat, lon)}</span>
    <a href="https://www.google.com/maps/search/?api=1&query=${pair}" target="_blank" rel="noopener">Google Maps</a>
    <button class="copy" data-copy="${pair}">Copy</button></div>`;
}

function wireGpsLinks(parent) {
  parent.querySelectorAll('.gps a').forEach(link => link.onclick = e => e.stopPropagation());
  parent.querySelectorAll('.gps .copy').forEach(button => button.onclick = e => {
    e.stopPropagation();
    navigator.clipboard.writeText(button.dataset.copy).then(() => { button.textContent = 'Copied'; setTimeout(() => button.textContent = 'Copy', 1500); });
  });
}

function showIncident() {
  const where = incident ? gpsText(incident.lat, incident.lon) : 'not set';
  $('place').textContent = incident && incident.name ? `${incident.name.split(',')[0]} (${where})` : where;
  $('alerts').dataset.html = '';
  render();
}

async function saveLocation(text, name) {
  const response = await fetch('/api/location', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({text, name})});
  if (!response.ok) return false;
  incident = await response.json();
  $('lmodal').classList.remove('open');
  showIncident();
  return true;
}

// Coordinates or a map link are saved directly; anything else is searched as a place name
async function saveIncident() {
  const text = $('lin').value.trim();
  if (!text) return;
  $('places').innerHTML = '';
  $('lerr').textContent = 'Searching ...';
  if (await saveLocation(text)) return;
  const response = await fetch(`/api/places?q=${encodeURIComponent(text)}`);
  if (!response.ok) { $('lerr').textContent = 'Place search needs an internet connection. You can paste coordinates instead.'; return; }
  const places = await response.json();
  if (!places.length) { $('lerr').textContent = 'No place found with this name. Try another spelling, e.g. add ", Oman".'; return; }
  $('lerr').textContent = '';
  $('places').innerHTML = places.map((p, i) => `<button data-i="${i}">${p.name}<small>${gpsText(p.lat, p.lon)}</small></button>`).join('');
  $('places').querySelectorAll('button').forEach(button => button.onclick = () => {
    const p = places[Number(button.dataset.i)];
    saveLocation(`${p.lat}, ${p.lon}`, p.name);
  });
}

function openAlert(a) {
  selectedAlert = a.n;
  $('mtitle').textContent = `Alert ${a.n}: possible person detected by ${a.drone}`;
  $('mtitle').textContent = a.phone ? `Alert ${a.n}: phone signal located by the rescue vehicle` : $('mtitle').textContent;
  $('mimg').hidden = a.phone;
  $('mphone').hidden = !a.phone;
  if (!a.phone) $('mimg').src = `/evidence?run=${encodeURIComponent(runId)}&file=${encodeURIComponent(a.image)}`;
  let info = a.phone
    ? `Time ${a.t.toFixed(1)} s · estimated position (${a.x.toFixed(2)}, ${a.y.toFixed(2)}) m · located from the phone-signal strength measured by the drones; the camera did not see this person, who may be under debris`
    : `Time ${a.t.toFixed(1)} s · estimated position (${a.x.toFixed(2)}, ${a.y.toFixed(2)}) m · ` +
      (a.thermal ? 'warm body found by the thermal camera' : `YOLOv8 confidence ${(a.conf * 100).toFixed(1)} %`) +
      (a.confirmed ? ' · confirmed by phone signal' : '');
  if ($('truth').checked) {
    const near = mission.victims.map(v => [Math.hypot(v.x - a.x, v.y - a.y), v]).sort((p, q) => p[0] - q[0])[0];
    if (near) info += near[0] <= 3 ? ` · matches ${near[1].name} (${near[1].kind.toLowerCase()}), error ${near[0].toFixed(2)} m` : ' · no victim within 3 m (false alert)';
  }
  $('minfo').textContent = info;
  $('mgps').innerHTML = gpsLinks(a);
  wireGpsLinks($('mgps'));
  $('modal').classList.add('open');
  render();
}

function render() {
  if (!mission) return;
  const cover = searched(t);
  kpis(t, cover);
  drawMap(t, cover);
  droneCards(t);
  alertList(t);
  missionLog(t);
  $('clock').textContent = `Simulation time ${Math.round(t)} s`;
  $('maptitle').textContent = mission.seed !== null ? `seed ${mission.seed}` : '';
}

// A finished live mission stays on screen when Webots starts a new one
// (for example the next seed of run_experiments.py) until the user asks for it.
let waiting = null;

function lastTime(m) { return Math.max(0, ...m.drones.map(d => d.track.length ? d.track.at(-1)[0] : 0)); }

function finished(m) {
  return m.drones.length > 0 && m.drones.every(d => d.track.length && ['DONE', 'CRASHED'].includes(STATES[d.track.at(-1)[4]]));
}

function isNewMission(old, data) { return data.seed !== old.seed || lastTime(data) < lastTime(old) - 2; }

function showBanner() {
  const done = runId === 'live' && mission && finished(mission);
  $('banner').hidden = !done;
  $('newmission').hidden = !waiting;
  $('bannertext').textContent = waiting
    ? 'Mission complete. The results stay on screen. A new mission has started in Webots.'
    : 'Mission complete. All drones have landed.';
}

async function load() {
  const response = await fetch(`/api/mission?run=${encodeURIComponent(runId)}`, {cache: 'no-store'});
  if (!response.ok) return;
  const data = await response.json();
  if (runId === 'live' && mission && finished(mission) && isNewMission(mission, data)) {
    waiting = data;
    showBanner();
    return;
  }
  mission = data;
  const end = endTime(), slider = $('time');
  slider.max = Math.ceil(end);
  if (runId === 'live') t = end;
  showBanner();
  render();
}

function selectRun(id) {
  runId = id;
  selectedAlert = null;
  mission = null;
  waiting = null;
  stop();
  const live = id === 'live';
  $('mode').className = 'badge ' + (live ? 'live' : 'replay');
  $('mode').textContent = live ? 'LIVE' : 'REPLAY';
  $('timebar').style.display = live ? 'none' : 'flex';
  load().then(() => { if (!live) { t = endTime(); $('time').value = t; render(); } });
}

function stop() { clearInterval(playing); playing = null; $('play').textContent = 'Play'; }

$('play').onclick = () => {
  if (playing) return stop();
  if (t >= endTime()) t = 0;
  $('play').textContent = 'Pause';
  playing = setInterval(() => {
    t = Math.min(endTime(), t + Number($('speed').value) * 0.1);
    $('time').value = t;
    render();
    if (t >= endTime()) stop();
  }, 100);
};
$('time').oninput = e => { t = Number(e.target.value); render(); };
$('run').onchange = e => selectRun(e.target.value);
$('truth').onchange = () => { $('truthlegend').hidden = !$('truth').checked; render(); };
$('mclose').onclick = () => { $('modal').classList.remove('open'); selectedAlert = null; render(); };
$('modal').onclick = e => { if (e.target === $('modal')) $('mclose').onclick(); };
$('placebtn').onclick = () => {
  $('lin').value = '';
  $('lerr').textContent = '';
  $('places').innerHTML = '';
  $('lmodal').classList.add('open');
  $('lin').focus();
};
$('lsave').onclick = saveIncident;
$('lin').onkeydown = e => { if (e.key === 'Enter') saveIncident(); };
$('lcancel').onclick = () => $('lmodal').classList.remove('open');
$('allbtn').onclick = openAllOnMap;
$('aclose').onclick = () => $('amodal').classList.remove('open');
$('akml').onclick = downloadKml;

fetch('/api/location').then(r => r.json()).then(data => { if ('lat' in data) incident = data; showIncident(); });

$('newmission').onclick = () => {
  mission = waiting;
  waiting = null;
  selectedAlert = null;
  t = endTime();
  showBanner();
  render();
};

// Finished experiment runs appear in the list without reloading the page
async function refreshRuns() {
  const runs = await (await fetch('/api/runs')).json();
  const html = runs.map(r => `<option value="${r.id}">${r.label}</option>`).join('');
  if ($('run').dataset.html !== html) {
    $('run').dataset.html = html;
    $('run').innerHTML = html;
    $('run').value = runId;
  }
}

refreshRuns().then(() => selectRun('live'));
setInterval(refreshRuns, 20000);
setInterval(() => { if (runId === 'live') load(); }, 1000);
</script>
</body>
</html>
"""


def main():
    """Start the dashboard web server on localhost and open it in the browser."""
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"Mission dashboard running at {url}  (Ctrl+C to stop)")
    threading.Timer(1.0, webbrowser.open, [url]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Dashboard stopped")


if __name__ == "__main__":
    main()
