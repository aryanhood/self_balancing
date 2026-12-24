<div align="center">

# Upright

**Keeping a two-wheeled robot standing — and keeping it where you left it.**

[![CI](https://github.com/aryanhood/self_balancing/actions/workflows/ci.yml/badge.svg)](https://github.com/aryanhood/self_balancing/actions/workflows/ci.yml)
[![Deploy](https://github.com/aryanhood/self_balancing/actions/workflows/deploy.yml/badge.svg)](https://github.com/aryanhood/self_balancing/actions/workflows/deploy.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[**Open the live simulator →**](https://aryanhood.github.io/self_balancing/)

[![Upright simulator](assets/upright-live.png)](https://aryanhood.github.io/self_balancing/)

</div>

---

## The problem

Balancing is the easy half. A tilt-only PID loop will catch a robot after a shove — and then quietly roll it **60 cm across the floor**, because nothing in that loop cares where the wheels are. Put it on real hardware and it gets worse: the gyro drifts, the encoder is quantized, the motor ignores small commands, and every reading arrives a few milliseconds late.

Upright treats this as one problem, not two. It models the full robot, designs a controller that regulates tilt *and* position together, and then proves that controller survives the sensor and actuator flaws it will meet outside a simulator.

## Results

A 0.15 rad shove at t = 1 s, simulated on the full nonlinear model for 6 s with a ±15 N motor limit:

| | Tilt PID | State-feedback LQR |
|---|---:|---:|
| Peak tilt | 8.56° | 8.54° |
| Distance drifted | 0.602 m | **0.026 m** |
| Control effort (Σu²) | 494.7 | **252.7** |

Same recovery, **96% less drift, half the motor effort.**

<p align="center">
  <img src="plots/pid_vs_lqr_theta.png" width="49%" alt="Tilt response, PID vs LQR" />
  <img src="plots/pid_vs_lqr_u.png" width="49%" alt="Control effort, PID vs LQR" />
</p>

### Under realistic hardware

With a noisy, biased IMU, 2000 tick/m encoders and a ±0.25 N motor deadband, the output-feedback controller stays upright across all 14 stress cases:

| Swept parameter | Range | Peak tilt | Final position |
|---|---|---:|---:|
| Payload mass | −25% … +35% | 8.49° – 8.52° | ≈ −0.10 m |
| Loop delay | 0 … 20 ms | 8.50° – 8.54° | ≈ −0.10 m |
| Gyro bias | ±0.08 rad/s | 8.44° – 8.61° | −0.13 … −0.02 m |

The gyro bias is estimated online to within 0.009 rad/s, so the robot doesn't slowly lean as the sensor warms up.

## How it works

```mermaid
flowchart LR
    subgraph Sensors
        E[Wheel encoder]
        A[Accelerometer]
        G[Gyroscope]
    end
    E & A & G --> K["Kalman filter<br/>position, velocity, tilt, rate, gyro bias"]
    K --> L["LQR gain<br/>u = −K·x̂"]
    L --> S["Saturation ±15 N"]
    S --> P["Robot<br/>nonlinear dynamics"]
    P -.-> Sensors
```

1. **Model.** Coupled cart-and-pendulum dynamics derived from Newton–Euler, integrated with RK4. The upright point is linearized analytically and checked for full controllability.
2. **Discretize.** Exact zero-order-hold conversion at the 100 Hz loop rate, so the gains designed are the gains that run.
3. **Control.** Discrete LQR from the Riccati equation. One gain vector weighs tilt, rate, position and velocity against motor effort.
4. **Estimate.** A five-state Kalman filter fuses the three sensors and tracks gyro bias as an extra state. By the separation principle, the estimator and controller are designed independently and combined.
5. **Deploy.** The steady-state matrices are exported into a header-only, allocation-free C++17 controller. It ships with its own native plant and sensor models, so the exact code destined for a microcontroller is tested in closed loop on Linux, macOS and Windows, and checked against the Python design to 1e-10.

## Repository layout

```
src/
  physics/     plant model, linearization, sensor and actuator imperfections
  control/     PID, LQR, Kalman filter + LQG
  simulation/  PID vs LQR benchmark
scripts/       robustness sweep, plotting
firmware/      C++17 controller, plant and hardware models, closed-loop tests
web/           React + TypeScript simulator (same physics, in the browser)
tests/         stability, controllability and firmware-parity checks
config/        plant parameters and controller tuning
```

## Running it

**Python** (3.10+)

```bash
pip install -r requirements.txt
pytest -q                                  # test suite
python -m src.simulation.compare_pid_vs_lqr  # benchmark
python scripts/robustness_envelope.py      # hardware stress sweep
```

**Firmware** (any C++17 compiler)

```bash
cmake -S firmware -B firmware/build && cmake --build firmware/build
ctest --test-dir firmware/build --output-on-failure   # unit + closed-loop tests
./firmware/build/upright_example --csv > run.csv      # stream a full trajectory
```

**Web simulator** (Node 20+)

```bash
cd web
npm ci
npm run dev     # local dev server
npm run check   # typecheck, lint, tests, production build
```

Every push to `main` runs all three test suites and publishes the simulator to GitHub Pages.

## Tuning

All physical parameters and controller weights live in [`config/`](config). Change the robot's mass, height or motor limit in `plant.json`, or adjust how much the LQR cares about position versus tilt in `lqr.json`. Then rerun the benchmark.

## References

- Åström, K. J. & Murray, R. M. *Feedback Systems: An Introduction for Scientists and Engineers.* Princeton University Press, 2008.
- Franklin, G. F., Powell, J. D. & Emami-Naeini, A. *Feedback Control of Dynamic Systems.* Pearson, 2015.
- Kalman, R. E. "A New Approach to Linear Filtering and Prediction Problems." *Journal of Basic Engineering* 82(1), 1960.

## License

[MIT](LICENSE)
