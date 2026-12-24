"""Physical, control-theoretic, and hardware-impairment invariants for Upright."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.control.estimator import LQGController, StateKalmanFilter
from src.control.lqr import LQRController
from src.physics.plant import InvertedPendulumPlant, PlantParams
from src.physics.sensors import HardwareSensorModel, SensorConfig
from src.simulation.compare_pid_vs_lqr import run_comparison, simulate_impulse


def _load_json(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def test_plant_is_controllable_unstable_and_physically_consistent() -> None:
    params = PlantParams.from_json(ROOT / "config" / "plant.json")
    plant = InvertedPendulumPlant(params)
    _, b = plant.linearize()

    assert plant.controllability_rank() == 4
    open_poles = plant.open_loop_poles()
    assert float(np.max(np.real(open_poles))) > 4.0, "Upright inverted pendulum must be open-loop unstable"

    # Pushing wheels forward (+u) at upright equilibrium must accelerate the chassis backward (ddtheta < 0)
    deriv = plant.derivatives(np.zeros(4, dtype=np.float64), force_n=5.0)
    assert deriv[1] > 0.0
    assert deriv[3] < 0.0
    assert b[1, 0] > 0.0
    assert b[3, 0] < 0.0


def test_lqr_stabilizes_all_four_closed_loop_modes() -> None:
    params = PlantParams.from_json(ROOT / "config" / "plant.json")
    plant = InvertedPendulumPlant(params)
    a, b = plant.linearize()
    lqr = LQRController.from_config(a, b, _load_json(ROOT / "config" / "lqr.json"))

    closed_poles = lqr.closed_loop_poles()
    assert np.all(np.real(closed_poles) < -0.5)


def test_discrete_dlqr_and_kalman_filter_are_schur_stable() -> None:
    params = PlantParams.from_json(ROOT / "config" / "plant.json")
    plant = InvertedPendulumPlant(params)
    ad, bd = plant.discretize()
    dlqr = LQRController.from_config(ad, bd, _load_json(ROOT / "config" / "lqr.json"), discrete=True)
    kf = StateKalmanFilter(ad, bd)

    assert float(np.max(np.abs(dlqr.closed_loop_poles()))) < 0.999
    assert float(np.max(np.abs(kf.observer_poles()))) < 0.999


def test_lqr_rejects_uncontrollable_plant() -> None:
    a = np.array([[0.0, 1.0], [0.0, 0.0]])
    b = np.array([[0.0], [0.0]])
    with pytest.raises(ValueError, match="not fully controllable"):
        LQRController(a, b, np.eye(2), np.eye(1))


def test_lqr_uses_less_effort_and_eliminates_wheel_drift_under_nonlinear_rk4() -> None:
    pid_run, lqr_run = run_comparison(ROOT / "config")
    limit = PlantParams.from_json(ROOT / "config" / "plant.json").force_limit_n

    # Both controllers respect the exact same actuator saturation limits
    assert float(np.max(np.abs(pid_run.forces_n))) <= limit + 1e-12
    assert float(np.max(np.abs(lqr_run.forces_n))) <= limit + 1e-12

    # Both stay upright and settle close to vertical
    assert pid_run.max_tilt_deg < 15.0
    assert lqr_run.max_tilt_deg < 15.0
    assert abs(pid_run.final_angle_rad) < 0.01
    assert abs(lqr_run.final_angle_rad) < 0.01

    # Full-state LQR cuts motor effort and returns the wheelbase to its starting mark
    assert lqr_run.sum_effort_sq < 0.7 * pid_run.sum_effort_sq
    assert abs(lqr_run.final_position_m) < 0.05
    assert abs(pid_run.final_position_m) > 0.4


def test_controllers_recover_from_hard_nonlinear_shove() -> None:
    params = PlantParams.from_json(ROOT / "config" / "plant.json")
    plant = InvertedPendulumPlant(params)
    a, b = plant.linearize()
    lqr = LQRController.from_config(a, b, _load_json(ROOT / "config" / "lqr.json"))

    run = simulate_impulse(plant, lqr, duration_s=6.0, impulse_time_s=0.5, impulse_rad=0.25)
    assert run.max_tilt_deg < 20.0
    assert abs(run.final_angle_rad) < 0.01
    assert abs(run.final_position_m) < 0.08


def test_lqg_survives_noisy_imu_gyro_bias_delay_deadband_and_mass_mismatch() -> None:
    nominal = PlantParams.from_json(ROOT / "config" / "plant.json")
    nominal_plant = InvertedPendulumPlant(nominal)
    ad, bd = nominal_plant.discretize()
    dlqr = LQRController.from_config(ad, bd, _load_json(ROOT / "config" / "lqr.json"), discrete=True)
    kf = StateKalmanFilter(ad, bd)
    lqg = LQGController(kf, dlqr)

    # True robot is 15% heavier with 5% higher CoM than the controller's nominal model
    mismatched_plant = InvertedPendulumPlant(
        PlantParams(
            M_base_kg=nominal.M_base_kg,
            m_body_kg=nominal.m_body_kg * 1.15,
            com_height_m=nominal.com_height_m * 1.05,
            body_inertia_kg_m2=nominal.body_inertia_kg_m2 * 1.15,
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
            gyro_bias_rad_s=0.03,
            delay_steps=1,
            motor_deadband_n=0.25,
        ),
        seed=42,
    )

    state = np.zeros(4, dtype=np.float64)
    max_tilt_deg = 0.0
    dt = nominal.sampling_time_s
    for k in range(800):
        t = k * dt
        if abs(t - 1.5) < dt / 2.0:
            state[2] += 0.15
        reading = sensors.sample(state)
        cmd = lqg.step(reading)
        actual_force = sensors.apply_actuator(cmd)
        state = mismatched_plant.step_rk4(state, actual_force, dt)
        max_tilt_deg = max(max_tilt_deg, abs(float(state[2])) * 180.0 / np.pi)

    assert max_tilt_deg < 12.0
    assert abs(float(state[2])) * 180.0 / np.pi < 2.5
    assert abs(float(state[0])) < 0.25
    # Online gyro bias estimate converges close to true +0.03 rad/s bias
    assert abs(kf.estimated_gyro_bias - 0.03) < 0.012


def _parse_cpp_numbers(block: str) -> list[float]:
    return [float(tok) for tok in re.findall(r"[-+]?\d+\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+\.0", block)]


def test_cpp17_firmware_header_matches_python_lqg_gains() -> None:
    header = (ROOT / "firmware" / "include" / "upright_controller.hpp").read_text(encoding="utf-8")
    params = PlantParams.from_json(ROOT / "config" / "plant.json")
    plant = InvertedPendulumPlant(params)
    ad, bd = plant.discretize()
    dlqr = LQRController.from_config(ad, bd, _load_json(ROOT / "config" / "lqr.json"), discrete=True)
    kf = StateKalmanFilter(ad, bd)

    k_block = re.search(r"kLqrGain\s*=\s*\{(.*?)\};", header, re.S)
    f_block = re.search(r"kF\s*=\s*\{\{(.*?)\}\};", header, re.S)
    g_block = re.search(r"kG\s*=\s*\{(.*?)\};", header, re.S)
    l_block = re.search(r"kL\s*=\s*\{\{(.*?)\}\};", header, re.S)
    assert k_block and f_block and g_block and l_block

    cpp_k = np.array(_parse_cpp_numbers(k_block.group(1)), dtype=np.float64)
    cpp_f = np.array(_parse_cpp_numbers(f_block.group(1)), dtype=np.float64).reshape(5, 5)
    cpp_g = np.array(_parse_cpp_numbers(g_block.group(1)), dtype=np.float64)
    cpp_l = np.array(_parse_cpp_numbers(l_block.group(1)), dtype=np.float64).reshape(5, 3)

    assert np.allclose(cpp_k, dlqr.K[0], atol=1e-10)
    assert np.allclose(cpp_f, kf.F, atol=1e-10)
    assert np.allclose(cpp_g, kf.G[:, 0], atol=1e-10)
    assert np.allclose(cpp_l, kf.L, atol=1e-10)
