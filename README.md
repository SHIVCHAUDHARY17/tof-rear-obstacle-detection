# ToF Rear Obstacle Detection

**Optical obstacle detection for automotive rear lamps: Time-of-Flight sensor model, concept comparison, rule-based vs. ML detection, and a fixed-point C port for a microcontroller.**

![CI](https://github.com/SHIVCHAUDHARY17/tof-rear-obstacle-detection/actions/workflows/ci.yml/badge.svg)

![demo](docs/demo.gif)

*Left: 3D points from two 8x8 ToF sensors in the rear lamps (grey = road, red = confirmed obstacle). Middle: the raw 8x8 range maps (red boxes = zones on the obstacle). Right: reported distance vs. ground truth for the rule-based detector and the CNN. Bottom: the warning the lamp would show.*

---

## The question

If a car's **rear lamps** carry small optical sensors, can they reliably detect obstacles behind the car (people, poles, bins, a parked car, a curb) in sunlight, at night, with a dirty lens or road spray? And should the detection be **rule-based** or **learned**?

This project answers that end to end, in simulation:

| Step | What I built | Where |
|---|---|---|
| 1. Sensor physics | Direct ToF (dToF) model: 940 nm flash, SPAD photon-timing histograms per zone, ambient sunlight, target reflectivity and angle, dirty cover glass (crosstalk + scattering), spray/fog (attenuation, backscatter, droplets) | [`tofrear/sensor.py`](tofrear/sensor.py) |
| 2. On-sensor processing | Histogram -> up to 2 targets per zone (matched filter, peak search, sub-bin interpolation, SNR status), like a multizone ToF reports over I2C | `MultizoneToF.process` |
| 3. Scenarios + ground truth | Car reversing towards 9 obstacle types (dark/light variants) in 6 conditions, incl. a driveway ramp | [`tofrear/scenarios.py`](tofrear/scenarios.py) |
| 4. Sensor concept comparison | 2x 8x8 (60 / 45 deg), 1x 8x8 centre, 2x 4x4, 2x single-zone ToF, 2x IR triangulation | [`tofrear/rigs.py`](tofrear/rigs.py) |
| 5. Rule-based detector | Gating, back-projection, robust road model, near-field veil detection, persistence, clustering, 2-of-3 confirmation | [`tofrear/detect_rule.py`](tofrear/detect_rule.py) |
| 6. ML detector | 54 k-parameter CNN on the same zone data, same confirmation step | [`tofrear/detect_ml.py`](tofrear/detect_ml.py) |
| 7. Evaluation | Coverage maps, detection rate, false alarms, distance accuracy, missed critical events, out-of-distribution test | [`tofrear/evaluate.py`](tofrear/evaluate.py) |
| 8. Embedded C | Fixed-point C99 port of the rule-based detector, no malloc / no float, checked against Python, cross-compiled for Cortex-M4 | [`firmware/`](firmware/) |

> **Honest scope:** everything here is simulated. The sensor parameters give datasheet-like behaviour for this class of sensor (about 4 m on bright targets in the dark, much less on dark targets in sunlight). They are not a model of one specific part. The next step is a hardware bench (see [Next steps](#next-steps)).

---

## Setup

![setup](docs/setup.png)

* One **8x8 multizone dToF** sensor in each rear lamp (y = +/-0.72 m, z = 0.85 m), toed in 12 deg, pitched 20 deg down, 60 x 60 deg field of view, 15 Hz.
* **Protected corridor:** 3.0 m behind the bumper, 2.0 m wide. Anything taller than 10 cm inside it is an obstacle.
* Up to **2 targets per zone**, so a zone that sees both a person and the road behind them reports both ranges.

### What the sensor sees

![histograms](docs/histograms.png)

The same child, 1.8 m behind the car, seen by one zone:
* **Night:** a clean peak.
* **Direct sun:** the same peak sits on about 50 ambient photons per bin. Dark targets disappear into this noise first.
* **Dirty cover glass:** a strong crosstalk peak at 0 m, plus a weaker real return.
* **Road spray:** backscatter close to the sensor and random droplet echoes.

---

## Results

Test set: **384 reversing sequences, 23,418 frames** (6 conditions x 9 obstacles x dark/light x 5 lateral positions, plus empty roads). The CNN was trained on a separate set of 900 random sequences (54,422 frames).

![results](docs/results.png)

| Overall (test set) | Rule-based | CNN |
|---|---|---|
| Detected while obstacle < 1 m (frames) | **95.6 %** | 91.0 % |
| Sequences where an obstacle got within 1 m and was **never** reported | **0 / 270** | 13 / 270 |
| False-alarm frames | **0.3 %** | 1.7 % |
| Distance error, mean / 95th percentile | **5.9 / 10.3 cm** | 11.7 / 33.9 cm |
| First detection (median distance) | 2.13 m | **2.73 m** |
| Curbs (15 cm), detected when < 1 m | 40 % | **99 %** |
| Needs training data | no | yes |
| **CNN trained without ramps, tested on a ramp: false alarms** | – | **79 %** |

### What this means

* **Rules are the safety layer.** No missed close obstacle, very few false alarms, centimetre accuracy, and every decision can be traced to one rule. It even flags spray and fog itself (*degraded* in 99 % of spray frames).
* **The CNN sees earlier and handles curbs.** It warns about 0.6 m earlier and finds low curbs that the road model treats as a ramp. But it has more false alarms, 2-3x larger distance errors and 13 sequences where a close obstacle was never reported (all of them the 25 cm low box).
* **The CNN only knows what it was trained on.** A CNN that never saw a driveway ramp raised a false alarm on **79 %** of ramp frames. The rules handle ramps without being told about them.
* **Recommendation:** a hybrid. The rule-based detector makes the safety decisions and the CNN adds early warnings. Low obstacles near the bumper need a sensor that looks down more steeply, or ultrasonic sensors.

### Sensor concept comparison

![coverage](docs/coverage_dark_sun.png)

| Concept | Coverage: child, night | Coverage: dark child, sun | Coverage: 10 cm pole | Detected < 1 m | False alarms | Distance error | Relative cost | Complexity |
|---|---|---|---|---|---|---|---|---|
| **2x 8x8 dToF 60 deg (lamps)** | **94 %** | 39 % | 56 % | **89 %** | 0.2 % | 6.3 cm | medium | medium |
| 2x 8x8 dToF 45 deg (lamps) | 90 % | **52 %** | 62 % | 81 % | 0.9 % | 6.9 cm | medium | medium |
| 1x 8x8 dToF (centre) | 71 % | 25 % | 35 % | 50 % | 0.2 % | 7.7 cm | low-medium | medium |
| 2x 4x4 dToF (lamps) | 87 % | 39 % | 52 % | 79 % | 0.5 % | 8.5 cm | medium | medium |
| 2x single-zone ToF | 75 % | 34 % | 63 % | 67 % | 4.1 % | 15.7 cm | low | low |
| 2x IR triangulation | 13 % | 0 % | 5 % | 52 % | 0.0 % | 6.7 cm | very low | very low |

*Coverage = share of the corridor where the obstacle is reported. "Detected < 1 m", false alarms and error come from a subset of the test suite. Cost and complexity are relative and indicative.*

**Findings**
* **Two lamp sensors beat one centre sensor:** one sensor leaves blind corners close to the car.
* **Wide vs. standard field of view is a real trade-off.** 60 deg covers the corners close to the bumper. In sunlight, each wider zone collects more ambient light, so the range on dark targets drops from about 1.9 m to 1.3 m.
* **Zone count matters:** 4x4 zones mix the obstacle and the road in one zone, so accuracy gets worse. Single-zone sensors cannot separate the road from an obstacle at all, so they have to look level and miss everything low.
* **IR triangulation** is cheap and accurate up to 1.5 m, but it only sees along a thin beam and fails in sunlight.

More coverage maps: [child at night](docs/coverage_child_night.png), [pole](docs/coverage_pole.png).

---

## Rule-based detector

```text
targets per zone  ->  1 gate (VALID, range >= 0.15 m, sigma <= 10 cm)
                  ->  2 back-project zone ray x range + mounting pose  -> 3D point
                  ->  3 road model  z = b * max(x - x_h, 0)   (flat road or ramp, 2-pass robust fit)
                  ->  4 obstacle = height above road > 12 cm, inside corridor
                  ->  5 near-field veil: >= 35 % of zones see a weak return < 0.35 m -> ignore weak near returns, report DEGRADED
                  ->  6 persistence: same/neighbour zone had an obstacle at a similar range last frame
                  ->  7 cluster: >= 2 obstacle points within 35 cm
                  ->  8 confirm in 2 of 3 frames, report median distance
```

Each rule exists because of one physical effect in the sensor model:

| Rule | Physical effect |
|---|---|
| Range gate 0.15 m | Cover-glass crosstalk, spray backscatter |
| Road model with hinge | Driveway ramps would otherwise be "obstacles" |
| Veil detection | Spray and fog fill every zone with weak near returns |
| Persistence | Droplets are random from frame to frame, real objects are not |
| 2-of-3 confirmation | Photon noise in sunlight |

## Embedded C port

[`firmware/tof_detect.c`](firmware/tof_detect.c) is the same detector in **fixed-point C99**: millimetres and Q14 direction vectors, 64-bit accumulators for the road fit, no heap and no floating point.

| Check | Result |
|---|---|
| Same decision as Python (1,548 frames, 24 random sequences) | **99.7 %** |
| Distance difference when both report | 0.5 mm mean |
| Cortex-M4 code size (`arm-none-eabi-gcc -Os`) | **2.0 kB** + 0.8 kB sensor config |
| Static RAM | 5.4 kB working buffers + 2.3 kB frame buffers |

[`firmware/mcu_example.c`](firmware/mcu_example.c) shows where it sits in a 15 Hz sensor loop. [`scripts/c_parity.py`](scripts/c_parity.py) replays simulated I2C data through the compiled C code, and CI runs it on every push.

---

## Run it

```bash
pip install -r requirements.txt
pytest -q                          # sensor model, detectors, C parity (13 tests)
python scripts/run_all.py          # all experiments  -> results/metrics.json   (~7 min, CPU)
python scripts/make_figures.py     # all figures + demo.gif -> docs/
make -C firmware tof_host          # C detector, host build
make -C firmware size              # Cortex-M4 size (needs arm-none-eabi-gcc)
```

```text
tofrear/      sensor model, scenarios, rigs, detectors, evaluation, plots
firmware/     fixed-point C detector, host replay tool, MCU example, generated rig config
scripts/      run_all.py, make_figures.py, c_parity.py
tests/        pytest suite
results/      metrics.json, coverage maps, trained CNN weights
docs/         figures and demo
```

## Limitations

* **Simulation only.** No real sensor data yet. Absolute ranges and percentages depend on the model parameters. The **comparisons** (rules vs. CNN, concept vs. concept) are the meaningful part.
* **Simple geometry.** Obstacles are boxes and cylinders, the road is flat or a ramp, and the car does not pitch or roll.
* **Assumed CNN size.** The CNN fits on a microcontroller in size, but I did not quantise or deploy it.

## Next steps

1. **Hardware bench:** two 8x8 multizone ToF evaluation boards and an STM32 Nucleo running `tof_detect.c`, behind a real lamp cover. Measure crosstalk, sunlight and dirt with the same metrics.
2. **Calibrate the model** with those measurements, then re-run the concept comparison.
3. **Hybrid detector:** rules for safety decisions, the CNN (int8) for early warning and curbs, with a monitor that rejects CNN outputs the rules contradict.
4. **Road testing** with a reference sensor (LiDAR or a tape-measured static setup) as ground truth.

---

*Shiv Chaudhary · [LinkedIn](https://www.linkedin.com/in/shiv1716/) · [GitHub](https://github.com/SHIVCHAUDHARY17)*
