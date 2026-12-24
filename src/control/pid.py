"""Tilt-angle PID controller with anti-windup and filtered rate damping."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray


class PIDController:
    """Discrete-time tilt PID controller using angular rate to avoid derivative kick.

    Positive tilt ``theta > 0`` (leaning forward) commands positive wheel force ``u > 0``
    so the wheelbase drives underneath the falling center of mass.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        dt: float,
        deriv_filter_tau: float = 0.02,
        output_limits: Sequence[float] = (-15.0, 15.0),
        integral_limits: Sequence[float] = (-0.5, 0.5),
        angle_index: int = 2,
        ang_vel_index: int = 3,
    ) -> None:
        if dt <= 0.0:
            raise ValueError(f"dt must be positive, got {dt}")
        if deriv_filter_tau < 0.0:
            raise ValueError(f"deriv_filter_tau must be non-negative, got {deriv_filter_tau}")
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.dt = float(dt)
        self.tau = float(deriv_filter_tau)
        self.output_limits = (float(output_limits[0]), float(output_limits[1]))
        self.integral_limits = (float(integral_limits[0]), float(integral_limits[1]))
        self.angle_index = angle_index
        self.ang_vel_index = ang_vel_index
        self.integral = 0.0
        self.filtered_rate = 0.0

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any], dt: float) -> PIDController:
        return cls(
            kp=float(cfg["kp"]),
            ki=float(cfg["ki"]),
            kd=float(cfg["kd"]),
            dt=dt,
            deriv_filter_tau=float(cfg.get("deriv_filter_tau", 0.02)),
            output_limits=cfg.get("output_limits", (-15.0, 15.0)),
            integral_limits=cfg.get("integral_limits", (-0.5, 0.5)),
        )

    def reset(self) -> None:
        """Clear integrator and derivative filter state."""
        self.integral = 0.0
        self.filtered_rate = 0.0

    def compute_control(self, state: Sequence[float] | NDArray[np.float64]) -> float:
        """Compute saturated horizontal wheel drive force (N) for the current state."""
        theta = float(state[self.angle_index])
        theta_dot = float(state[self.ang_vel_index])

        self.integral += theta * self.dt
        self.integral = max(self.integral_limits[0], min(self.integral_limits[1], self.integral))

        alpha = self.tau / (self.tau + self.dt) if self.tau > 0.0 else 0.0
        self.filtered_rate = alpha * self.filtered_rate + (1.0 - alpha) * theta_dot

        raw_u = self.kp * theta + self.ki * self.integral + self.kd * self.filtered_rate
        return float(max(self.output_limits[0], min(self.output_limits[1], raw_u)))
