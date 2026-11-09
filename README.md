# AI-Powered Drone Swarm for Search and Rescue

Bachelor thesis project, GUtech (German University of Technology in Oman), 2026.
Author: Wasan Al Nabhani · Supervisor: Dr. Nabil Sahli

A swarm of three simulated drones searches a 100 m × 100 m disaster area in
[Webots](https://cyberbotics.com/), finds visible, partially covered and completely
hidden victims, and sends their positions to a rescue vehicle. The whole system runs
in simulation; no real drones are used.

## What the system does

- **Coverage planning:** the area is split into three columns, and each drone flies
  boustrophedon (lawnmower) lanes in its own column at 10 m altitude.
- **Battery management:** a simulated battery model; a drone with low battery hands its
  remaining lanes to another drone, returns, has its battery swapped and rejoins the search.
- **Collision safety:** planned separation, staggered take-off, a clear zone around the
  landing pads and a reactive avoidance rule.
- **Victim detection with three sensors:**
  - RGB camera with a YOLOv8s model fine-tuned on synthetic Webots images,
  - a simulated thermal camera (also works at night),
  - phone-signal (RSSI) localisation, which finds victims buried under debris.
- **Rescue vehicle ground station:** merges alerts, locates phones by least squares and
  marks every alert as an unverified possible person.
- **Mission dashboard:** a local web page with the drones, the searched area, all alerts
  on a map and a replay of finished runs.

## Results (15 runs: 10 day, 5 night)

| Metric | Result |
|---|---|
| Victims found | 90 / 90 (30 / 30 completely hidden) |
| Alerts (correct / false) | 92 (90 / 2) |
| Mean localization error | 0.91 m (day), 0.98 m (night) |
| Coverage | 97.2 % |
| Mission time | 686 ± 55 s (day) |
| Crashes | 0 |

Detector on 300 synthetic test images (confidence 0.40): precision 0.986, recall 0.942.
All results are inside the simulator and do not measure performance on real images.

## Repository structure

```
ai/
  train_victim_detector.ipynb      training notebook (Google Colab, NVIDIA T4)
models/
  sar_yolov8s_webots.pt            fine-tuned YOLOv8s detector
webots_simulation/
  worlds/
    sar_vehicle_random_victims.wbt main mission world
    dataset_generator.wbt          world that generates the training images
    perception_probe.wbt           test of the pretrained model
  controllers/
    sar_random_victims_controller/ drone controller (flight, coverage, battery,
                                   swarm messages, perception, thermal, phone)
    sar_random_victims_dispatch/   rescue vehicle ground station
    sar_random_victims_supervisor/ places the victims and sets up each run
    sar_victim_phone/              phone carried by each victim
    dataset_generator/             synthetic dataset generator
    perception_probe/              pretrained-model test
  mission_dashboard.py             web dashboard
  evaluate_mission.py              evaluation of the last run against the true positions
  run_experiments.py               runs several missions in a row (batch)
  results/experiments/             final results of the 15 runs (summary.csv per batch)
```

## Requirements

- Windows 10 or 11
- [Webots R2025a](https://cyberbotics.com/)
- Python 3.12
- No GPU needed: detection runs on the CPU (about 0.6–0.8 s per frame)

## Installation

```cmd
cd C:\FYP_Drone_Swarm
python -m venv venv
venv\Scripts\pip install -r requirements.txt
```

In Webots, set the Python command to the virtual environment
(**Tools → Preferences → Python command**):
`C:\FYP_Drone_Swarm\venv\Scripts\python.exe`

## Running a mission

1. Open `webots_simulation/worlds/sar_vehicle_random_victims.wbt` in Webots.
2. Press **Run** (or **Fast**). The victims are placed at random positions, the drones
   take off and the mission ends when all drones have landed.
3. To repeat a run or to search at night, start Webots from CMD with these variables:

```cmd
set SAR_VICTIM_SEED=101
set SAR_NIGHT=1
"C:\Users\<user>\AppData\Local\Programs\Webots\msys64\mingw64\bin\webots.exe" webots_simulation\worlds\sar_vehicle_random_victims.wbt
```

## Dashboard

```cmd
venv\Scripts\python webots_simulation\mission_dashboard.py
```

The dashboard opens in the browser. **Live simulation** follows a running mission;
finished runs can be replayed from the list.

## Evaluation and batch experiments

After a mission:

```cmd
venv\Scripts\python webots_simulation\evaluate_mission.py
```

Several missions in a row (the logs of each run are saved under
`webots_simulation/results/experiments/<date_time>/`):

```cmd
venv\Scripts\python webots_simulation\run_experiments.py --seeds 101 202 303
venv\Scripts\python webots_simulation\run_experiments.py --seeds 101 202 303 --night
```

Note: on some Windows 11 machines, Smart App Control blocks Webots when it is started
by a script (`WinError 4551`). In that case, run the missions from Webots directly and
use `evaluate_mission.py` after each run.

## Training the detector

`ai/train_victim_detector.ipynb` trains YOLOv8s on 2,000 synthetic images
(1,400 train / 300 validation / 300 test) made with the `dataset_generator` world.
It was run on Google Colab with an NVIDIA T4 GPU (120 epochs, image size 1280).

## Limitations

- Simulation only: real images, wind and radio losses are not modelled.
- The thermal camera is synthetic and the phone signal model is simple.
- One scenario was tested: a flat 100 m × 100 m area, three drones and six victims.
