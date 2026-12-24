"""Nonlinear RK4 disturbance-rejection benchmark comparing PID and LQR."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from src.control.lqr import LQRController
from src.control.pid import PIDController
from src.physics.plant import InvertedPendulumPlant, PlantParams

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "config"
PLOTS_DIR = ROOT / "plots"


class Controller(Protocol):
    def reset(self) -> None: ...
    def compute_control(self, state: NDArray[np.float64]) -> float: ...


@dataclass(frozen=True, slots=True)
class SimulationRun:
    """Time-series trajectory and summary metrics for one disturbance test."""

    times: NDArray[np.float64]
    positions_m: NDArray[np.float64]
    angles_rad: NDArray[np.float64]
    forces_n: NDArray[np.float64]

    @property
    def final_angle_rad(self) -> float:
        return float(self.angles_rad[-1])

    @property
    def final_position_m(self) -> float:
        return float(self.positions_m[-1])

    @property
    def max_tilt_deg(self) -> float:
        return float(np.max(np.abs(self.angles_rad)) * 180.0 / np.pi)

    @property
    def sum_angle_sq(self) -> float:
        return float(np.sum(self.angles_rad**2))

    @property
    def sum_effort_sq(self) -> float:
        return float(np.sum(self.forces_n**2))


def load_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def simulate_impulse(
    plant: InvertedPendulumPlant,
    controller: Controller,
    *,
    duration_s: float = 6.0,
    impulse_time_s: float = 1.0,
    impulse_rad: float = 0.15,
) -> SimulationRun:
    """Simulate a nonlinear RK4 run with an angular impulse disturbance."""
    ts = plant.params.sampling_time_s
    steps = round(duration_s / ts)
    controller.reset()

    state = np.zeros(4, dtype=np.float64)
    times = np.empty(steps, dtype=np.float64)
    positions = np.empty(steps, dtype=np.float64)
    angles = np.empty(steps, dtype=np.float64)
    forces = np.empty(steps, dtype=np.float64)

    for k in range(steps):
        t = k * ts
        if abs(t - impulse_time_s) < ts / 2.0:
            state[2] += impulse_rad
        u = controller.compute_control(state)
        state = plant.step_rk4(state, u, ts)
        times[k] = t
        positions[k] = state[0]
        angles[k] = state[2]
        forces[k] = u

    return SimulationRun(
        times=times,
        positions_m=positions,
        angles_rad=angles,
        forces_n=forces,
    )


def write_log_csv(path: Path, run: SimulationRun) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["t", "x", "theta", "u"])
        for t, x_pos, theta, u in zip(
            run.times, run.positions_m, run.angles_rad, run.forces_n, strict=True
        ):
            writer.writerow([f"{t:.4f}", f"{x_pos:.6f}", f"{theta:.6f}", f"{u:.6f}"])


def run_comparison(config_dir: Path = CONFIG_DIR) -> tuple[SimulationRun, SimulationRun]:
    """Load configs, build the nonlinear plant + controllers, and run both benchmarks."""
    params = PlantParams.from_json(config_dir / "plant.json")
    plant = InvertedPendulumPlant(params)
    a, b = plant.linearize()

    pid = PIDController.from_config(load_json(config_dir / "pid.json"), params.sampling_time_s)
    lqr = LQRController.from_config(a, b, load_json(config_dir / "lqr.json"))

    return simulate_impulse(plant, pid), simulate_impulse(plant, lqr)


def main() -> None:
    pid_run, lqr_run = run_comparison()
    write_log_csv(PLOTS_DIR / "pid_log.csv", pid_run)
    write_log_csv(PLOTS_DIR / "lqr_log.csv", lqr_run)

    effort_drop = (1.0 - lqr_run.sum_effort_sq / pid_run.sum_effort_sq) * 100.0
    drift_drop = (1.0 - abs(lqr_run.final_position_m) / abs(pid_run.final_position_m)) * 100.0
    print(
        f"PID: final_theta={pid_run.final_angle_rad:.5f} rad, "
        f"final_x={pid_run.final_position_m:.3f} m, sum_u2={pid_run.sum_effort_sq:.2f}"
    )
    print(
        f"LQR: final_theta={lqr_run.final_angle_rad:.5f} rad, "
        f"final_x={lqr_run.final_position_m:.3f} m, sum_u2={lqr_run.sum_effort_sq:.2f}"
    )
    print(f"LQR savings: {effort_drop:.1f}% less effort, {drift_drop:.1f}% less position drift")


if __name__ == "__main__":
    main()
