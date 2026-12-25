# Urubots LIMO — Vision-Only Right-Lane Controller & Cone Avoidance

[![CI](https://github.com/Azmen1/urubots-limo-lane-controller/actions/workflows/ci.yml/badge.svg)](https://github.com/Azmen1/urubots-limo-lane-controller/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/Azmen1/urubots-limo-lane-controller)](https://github.com/Azmen1/urubots-limo-lane-controller/releases)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)

Pure computer-vision controller (OpenCV + NumPy, with no simulator telemetry used for control) to keep an autonomous vehicle (**DonkeySim** and **AgileX LIMO / Jetson Nano**) centered in the **right lane** and **bypass cones** via the left lane, smoothly returning to the right lane right after overtaking.

---

## Simulator Demo (DonkeySim)

<p align="center">
  <img src="docs/media/limo_cone_overtake.gif" alt="Real-time cone overtake in DonkeySim" width="480" />
</p>

| Right lane (`RIGHT`) | Left-lane dodge (`SHIFT_LEFT`) | Return to right lane (`RETURN_RIGHT`) |
| :---: | :---: | :---: |
| ![Right lane tracking](docs/media/limo_right_lane.png) | ![Cone avoidance maneuver](docs/media/limo_cone_avoidance.png) | ![Returning to right lane](docs/media/limo_return_lane.png) |

---

## Repository Structure

- `right_lane_controller.py` — Main vision-only controller (`RightLaneController`, `RightLaneConfig`):
  - Row-by-row perspective tracking of white lane markings (solid outer right border + dashed center divider).
  - Lane polarity detection (right vs. left with hysteresis) and solid-border crossing protection.
  - Cone-overtake finite state machine: `RIGHT → SHIFT_LEFT → PASS_CONE → RETURN_RIGHT → RIGHT` (ignores cones sitting in the left lane).
  - Optimized for ARM (Jetson Nano in `5W` mode: `~28 ms/frame`, stable `15+ FPS` on Python 3.8 + OpenCV 4.2 + NumPy 1.17).
- `limo_right_lane_runner.py` — Bridge runner for the **real AgileX LIMO** (Jetson Nano):
  - Dedicated capture thread for the **Orbbec Dabai DC1** USB camera (`/dev/video0`, `640x480 MJPG`).
  - Direct UART communication with the chassis STM32 on `/dev/ttyTHS1 @ 460800` bps (AgileX protocol `0x421 / 0x111 / 0x211 / 0x221 / 0x251..0x254`).
  - Automatic support for **Ackermann (`motion_mode = 1`, green LEDs)** and **4WD Differential (`motion_mode = 0`, yellow LEDs)**.
  - Safety: `0.5 s` watchdog, immediate `(0, 0)` stop on `Ctrl+C`, camera loss, or lane loss.
- `limo_lane_config.json` — Arena-calibrated parameters for the Dabai DC1 camera (`horizon_y = 24`, `W(y) = 1.298 * (y - 6.4)`, real white/orange HSV thresholds, smooth 4WD gains).
- `sim/` — DonkeySim runner and benchmark scripts (`run_race_cones_sim.py`, `run_outer_loop_sim.py`, `benchmark_outer_3x10.py`, `benchmark_3x10.py`).
- `benchmarks/` — Validated JSON benchmark results from the simulator.
- `tests/test_controller.py` — Deterministic synthetic-frame unit tests covering lane centering, steering polarity, the full cone-overtake FSM (`RIGHT → SHIFT_LEFT → PASS_CONE → RETURN_RIGHT → RIGHT`), left-lane cone rejection, and JSON config/benchmark validation.

> **Dependency note:** `requirements.txt` pins `numpy>=1.17.4,<2.0` to stay compatible with the **AgileX LIMO / Jetson Nano** host environment (Python 3.8 + OpenCV 4.2), where NumPy 2.x wheels are incompatible with older OpenCV binaries.

---

## Validated Simulator Results (DonkeySim — `race` Track with Cones)

- **Formal 10-lap benchmark** (`benchmarks/benchmark_race_cones_10laps.json`):
  - **10 / 10 laps completed** (`268.53 m` in `12 min 03 s`, `14,463` frames)
  - **0 collisions** (`40` right-lane cone overtakes + `10` clean passes alongside the left-lane cone)
  - **0 crossings** of the left outer border
  - Right-lane centering (`RIGHT`): `|e_lat| = 0.102`, **`96.01%`** centered (`<= 0.35`), **`99.41%`** inside lane (`<= 0.70`)
- **Additional 5-lap visual validation** (`benchmarks/race_cones_5laps_visual.json`):
  - **5 / 5 laps completed**, **20 / 20 clean overtakes**, **0 collisions**, **`96.27%`** centered (`99.46%` inside).
  - **Combined total:** **15 consecutive laps / 60 cones bypassed with 0 collisions**.

---

## Running on the Real AgileX LIMO (Jetson Nano — Host Python 3.8)

Copy `right_lane_controller.py`, `limo_right_lane_runner.py`, and `limo_lane_config.json` into the same directory as `limo_driver.py` (e.g., `~/urubots-car-framework/app/control/`).

```bash
# 1. Capture 1 frame + debug overlay + HSV masks (motors off)
python3 limo_right_lane_runner.py --capture /tmp/check.jpg

# 2. Live dry-run (camera + vision without actuating motors)
python3 limo_right_lane_runner.py --dry-run --duration 10

# 3. Safe actuator check (WHEELS OFF THE GROUND!)
python3 limo_right_lane_runner.py --test-actuators --max-speed 0.25

# 4. Run on the arena without cones
python3 limo_right_lane_runner.py --drive --no-cones --max-speed 0.24 --duration 60

# 5. Run on the arena WITH cone avoidance
python3 limo_right_lane_runner.py --drive --max-speed 0.24 --duration 90 --debug-dir /tmp/limo_run --save-every 6
```

## Running in the Simulator (DonkeySim)

```bash
# Continuous track with cones ('race')
PYTHONPATH=. python3 sim/run_race_cones_sim.py --scene race --laps 10

# Continuous outer loop without cones
PYTHONPATH=. python3 sim/run_outer_loop_sim.py --scene urban_no_conos --laps 10
```

## Running Unit Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

Distributed under the **MIT License** — see [LICENSE](LICENSE).
