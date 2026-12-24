"""Coupled nonlinear two-wheeled inverted pendulum dynamics and linearization.

State vector: ``x = [p, p_dot, theta, theta_dot]``
  - ``p``         : wheel contact position along the floor (m)
  - ``p_dot``     : horizontal velocity (m/s)
  - ``theta``     : chassis tilt angle from upright vertical (rad, positive = leaning forward)
  - ``theta_dot`` : chassis pitch angular velocity (rad/s)

Control input: ``u`` = net horizontal wheel drive force (N).
Pushing the wheels forward (``u > 0``) accelerates the chassis backward (``theta_ddot < 0``),
catching a forward fall.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import linalg


@dataclass(frozen=True, slots=True)
class PlantParams:
    """Physical parameters for a two-wheeled balancing robot."""

    M_base_kg: float = 0.8
    m_body_kg: float = 0.4
    com_height_m: float = 0.25
    body_inertia_kg_m2: float = 0.015
    wheel_damping_n_s_m: float = 0.15
    pitch_damping_n_m_s_rad: float = 0.02
    gravity_m_s2: float = 9.81
    force_limit_n: float = 15.0
    sampling_time_s: float = 0.01

    def __post_init__(self) -> None:
        positive_fields = (
            ("M_base_kg", self.M_base_kg),
            ("m_body_kg", self.m_body_kg),
            ("com_height_m", self.com_height_m),
            ("body_inertia_kg_m2", self.body_inertia_kg_m2),
            ("gravity_m_s2", self.gravity_m_s2),
            ("force_limit_n", self.force_limit_n),
            ("sampling_time_s", self.sampling_time_s),
        )
        for name, value in positive_fields:
            if value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.wheel_damping_n_s_m < 0.0 or self.pitch_damping_n_m_s_rad < 0.0:
            raise ValueError("Damping coefficients cannot be negative")

    @classmethod
    def from_json(cls, path: Path) -> PlantParams:
        raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            M_base_kg=float(raw["M_base_kg"]),
            m_body_kg=float(raw["m_body_kg"]),
            com_height_m=float(raw["com_height_m"]),
            body_inertia_kg_m2=float(raw["body_inertia_kg_m2"]),
            wheel_damping_n_s_m=float(raw["wheel_damping_n_s_m"]),
            pitch_damping_n_m_s_rad=float(raw["pitch_damping_n_m_s_rad"]),
            gravity_m_s2=float(raw["gravity_m_s2"]),
            force_limit_n=float(raw["force_limit_n"]),
            sampling_time_s=float(raw["sampling_time_s"]),
        )


class InvertedPendulumPlant:
    """Nonlinear RK4 plant and exact upright Jacobian linearization."""

    def __init__(self, params: PlantParams) -> None:
        self.params = params

    def clamp_force(self, force_n: float) -> float:
        limit = self.params.force_limit_n
        return float(max(-limit, min(limit, force_n)))

    def derivatives(self, state: NDArray[np.float64], force_n: float) -> NDArray[np.float64]:
        """Evaluate coupled nonlinear Newton-Euler equations of motion."""
        p = self.params
        _, p_dot, theta, theta_dot = (
            float(state[0]),
            float(state[1]),
            float(state[2]),
            float(state[3]),
        )
        u = self.clamp_force(force_n)

        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        total_mass = p.M_base_kg + p.m_body_kg
        ml = p.m_body_kg * p.com_height_m
        inertia_pivot = p.body_inertia_kg_m2 + p.m_body_kg * (p.com_height_m**2)

        denom = total_mass * inertia_pivot - (ml * cos_t) ** 2
        rhs_trans = u - p.wheel_damping_n_s_m * p_dot + ml * (theta_dot**2) * sin_t
        rhs_rot = ml * p.gravity_m_s2 * sin_t - p.pitch_damping_n_m_s_rad * theta_dot

        p_ddot = (inertia_pivot * rhs_trans - ml * cos_t * rhs_rot) / denom
        theta_ddot = (-ml * cos_t * rhs_trans + total_mass * rhs_rot) / denom
        return np.array([p_dot, p_ddot, theta_dot, theta_ddot], dtype=np.float64)

    def step_rk4(
        self,
        state: NDArray[np.float64],
        force_n: float,
        dt: float | None = None,
    ) -> NDArray[np.float64]:
        """Advance state by ``dt`` using 4th-order Runge-Kutta integration."""
        h = self.params.sampling_time_s if dt is None else float(dt)
        u = self.clamp_force(force_n)
        s = np.asarray(state, dtype=np.float64).reshape(4)
        k1 = self.derivatives(s, u)
        k2 = self.derivatives(s + 0.5 * h * k1, u)
        k3 = self.derivatives(s + 0.5 * h * k2, u)
        k4 = self.derivatives(s + h * k3, u)
        return s + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def linearize(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Analytical continuous-time Jacobian ``(A, B)`` around upright equilibrium."""
        p = self.params
        total_mass = p.M_base_kg + p.m_body_kg
        ml = p.m_body_kg * p.com_height_m
        inertia_pivot = p.body_inertia_kg_m2 + p.m_body_kg * (p.com_height_m**2)
        d0 = total_mass * inertia_pivot - ml**2

        a = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [
                    0.0,
                    -p.wheel_damping_n_s_m * inertia_pivot / d0,
                    -(ml**2 * p.gravity_m_s2) / d0,
                    p.pitch_damping_n_m_s_rad * ml / d0,
                ],
                [0.0, 0.0, 0.0, 1.0],
                [
                    0.0,
                    p.wheel_damping_n_s_m * ml / d0,
                    total_mass * ml * p.gravity_m_s2 / d0,
                    -p.pitch_damping_n_m_s_rad * total_mass / d0,
                ],
            ],
            dtype=np.float64,
        )
        b = np.array(
            [
                [0.0],
                [inertia_pivot / d0],
                [0.0],
                [-ml / d0],
            ],
            dtype=np.float64,
        )
        return a, b

    def controllability_rank(self) -> int:
        """Compute numerical rank of the Kalman controllability matrix."""
        a, b = self.linearize()
        n = a.shape[0]
        blocks = [np.linalg.matrix_power(a, i) @ b for i in range(n)]
        return int(np.linalg.matrix_rank(np.hstack(blocks)))

    def open_loop_poles(self) -> NDArray[np.complex128]:
        """Return eigenvalues of the open-loop linearized dynamics."""
        a, _ = self.linearize()
        return np.asarray(np.linalg.eigvals(a), dtype=np.complex128)

    def discretize(
        self, dt: float | None = None
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Exact zero-order-hold discretization ``(Ad, Bd)`` via matrix exponential."""
        h = self.params.sampling_time_s if dt is None else float(dt)
        a, b = self.linearize()
        n = a.shape[0]
        m = b.shape[1]
        aug = np.zeros((n + m, n + m), dtype=np.float64)
        aug[:n, :n] = a * h
        aug[:n, n:] = b * h
        exp_aug = np.asarray(linalg.expm(aug), dtype=np.float64)
        return exp_aug[:n, :n], exp_aug[:n, n:]
