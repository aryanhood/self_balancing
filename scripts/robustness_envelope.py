"""Deterministic closed-loop LQG robustness sweep across payload, loop-delay, and gyro-bias stress."""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.estimator import LQGController, StateKalmanFilter
from src.control.lqr import LQRController
from src.physics.plant import InvertedPendulumPlant, PlantParams
from src.physics.sensors import HardwareSensorModel, SensorConfig


@dataclass(frozen=True, slots=True)
class EnvelopeResult:
    sweep: str
    condition: str
    peak_tilt_deg: float
    final_tilt_deg: float
    final_pos_m: float
    bias_err_rad_s: float
    passed: bool


def _run_case(
    *,
    nominal: PlantParams,
    lqr_cfg: dict[str, Any],
    mass_scale: float = 1.0,
    delay_steps: int = 1,
    gyro_bias_rad_s: float = 0.03,
    sweep: str,
    condition: str,
) -> EnvelopeResult:
    nom_plant = InvertedPendulumPlant(nominal)
    ad, bd = nom_plant.discretize()
    dlqr = LQRController.from_config(ad, bd, lqr_cfg, discrete=True)
    kf = StateKalmanFilter(ad, bd)
    lqg = LQGController(kf, dlqr)

    actual_plant = InvertedPendulumPlant(
        PlantParams(
            M_base_kg=nominal.M_base_kg,
            m_body_kg=nominal.m_body_kg * mass_scale,
            com_height_m=nominal.com_height_m,
            body_inertia_kg_m2=nominal.body_inertia_kg_m2 * mass_scale,
            wheel_damping_n_s_m=nominal.wheel_damping_n_s_m,
            pitch_damping_n_m_s_rad=nominal.pitch_damping_n_m_s_rad,
            gravity_m_s2=nominal.gravity_m_s2,
            force_limit_n=nominal.force_limit_n,
            sampling_time_s=nominal.sampling_time_s,
        )
    )
    sensors = HardwareSensorModel(
        SensorConfig(
            encoder_ticks_per_m=2000.0,
            accel_sigma_rad=0.015,
            gyro_sigma_rad_s=0.025,
            gyro_bias_rad_s=gyro_bias_rad_s,
            delay_steps=delay_steps,
            motor_deadband_n=0.25,
        ),
        seed=42,
    )

    dt = nominal.sampling_time_s
    steps = int(round(6.0 / dt))
    state = np.zeros(4, dtype=np.float64)
    peak_tilt_deg = 0.0
    for k in range(steps):
        t = k * dt
        if abs(t - 1.0) < dt / 2.0:
            state[2] += 0.15
        reading = sensors.sample(state)
        cmd = lqg.step(reading)
        actual_force = sensors.apply_actuator(cmd)
        state = actual_plant.step_rk4(state, actual_force, dt)
        peak_tilt_deg = max(peak_tilt_deg, abs(float(state[2])) * 180.0 / math.pi)
        if abs(float(state[2])) > 0.8:
            break

    final_tilt_deg = float(state[2]) * 180.0 / math.pi
    final_pos_m = float(state[0])
    bias_err = abs(kf.estimated_gyro_bias - gyro_bias_rad_s)
    passed = peak_tilt_deg < 20.0 and abs(final_tilt_deg) < 3.0 and abs(final_pos_m) < 0.35
    return EnvelopeResult(
        sweep=sweep,
        condition=condition,
        peak_tilt_deg=round(peak_tilt_deg, 2),
        final_tilt_deg=round(final_tilt_deg, 3),
        final_pos_m=round(final_pos_m, 3),
        bias_err_rad_s=round(bias_err, 4),
        passed=passed,
    )


def main() -> int:
    nominal = PlantParams.from_json(ROOT / "config" / "plant.json")
    lqr_cfg: dict[str, Any] = json.loads((ROOT / "config" / "lqr.json").read_text(encoding="utf-8"))

    rows: list[EnvelopeResult] = []
    for pct in (-25, -15, 0, 15, 25, 35):
        rows.append(
            _run_case(
                nominal=nominal,
                lqr_cfg=lqr_cfg,
                mass_scale=1.0 + pct / 100.0,
                delay_steps=1,
                gyro_bias_rad_s=0.03,
                sweep="mass",
                condition=f"{pct:+d}% payload mass",
            )
        )
    for steps in (0, 1, 2):
        rows.append(
            _run_case(
                nominal=nominal,
                lqr_cfg=lqr_cfg,
                mass_scale=1.0,
                delay_steps=steps,
                gyro_bias_rad_s=0.03,
                sweep="delay",
                condition=f"{steps * 10} ms loop delay",
            )
        )
    for bias in (-0.08, -0.04, 0.0, 0.04, 0.08):
        rows.append(
            _run_case(
                nominal=nominal,
                lqr_cfg=lqr_cfg,
                mass_scale=1.0,
                delay_steps=1,
                gyro_bias_rad_s=bias,
                sweep="bias",
                condition=f"{bias:+.2f} rad/s gyro bias",
            )
        )

    print(f"{'sweep':<8} {'condition':<22} {'peak_deg':>9} {'final_deg':>10} {'pos_m':>8} {'bias_err':>9} {'status':>7}")
    for r in rows:
        tag = "PASS" if r.passed else "FAIL"
        print(
            f"{r.sweep:<8} {r.condition:<22} {r.peak_tilt_deg:>9.2f} {r.final_tilt_deg:>10.3f} "
            f"{r.final_pos_m:>8.3f} {r.bias_err_rad_s:>9.4f} {tag:>7}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
