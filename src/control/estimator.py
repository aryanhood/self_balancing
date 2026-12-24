"""5-state steady-state Kalman Filter and discrete LQG controller for noisy IMU + encoder fusion.

Augmented state vector: ``x_hat = [p, p_dot, theta, theta_dot, gyro_bias]``
Measurement vector:     ``y     = [encoder_pos_m, accel_theta_rad, gyro_rate_rad_s]``

Estimating ``gyro_bias`` online prevents steady-state lean and runaway wheel drift when a
real MEMS gyroscope drifts with temperature or turn-on offset.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg

from src.control.lqr import LQRController
from src.physics.sensors import SensorReading


class StateKalmanFilter:
    """Steady-state DARE Kalman estimator for ``[p, p_dot, theta, theta_dot, gyro_bias]``."""

    def __init__(
        self,
        Ad: ArrayLike,
        Bd: ArrayLike,
        Q_proc: ArrayLike | None = None,
        R_meas: ArrayLike | None = None,
    ) -> None:
        ad_arr = np.asarray(Ad, dtype=np.float64)
        bd_arr = np.asarray(Bd, dtype=np.float64).reshape(4, 1)

        self.F: NDArray[np.float64] = np.eye(5, dtype=np.float64)
        self.F[:4, :4] = ad_arr
        self.G: NDArray[np.float64] = np.zeros((5, 1), dtype=np.float64)
        self.G[:4, :] = bd_arr
        self.H: NDArray[np.float64] = np.array(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0, 1.0],
            ],
            dtype=np.float64,
        )

        self.Q_proc: NDArray[np.float64] = (
            np.diag([1e-5, 5e-3, 1e-5, 2e-2, 5e-6]).astype(np.float64)
            if Q_proc is None
            else np.asarray(Q_proc, dtype=np.float64)
        )
        self.R_meas: NDArray[np.float64] = (
            np.diag([1e-6, 0.015**2, 0.025**2]).astype(np.float64)
            if R_meas is None
            else np.asarray(R_meas, dtype=np.float64)
        )

        P = np.asarray(
            linalg.solve_discrete_are(self.F.T, self.H.T, self.Q_proc, self.R_meas),
            dtype=np.float64,
        )
        S = self.H @ P @ self.H.T + self.R_meas
        self.L: NDArray[np.float64] = np.asarray(
            P @ self.H.T @ np.linalg.inv(S),
            dtype=np.float64,
        )
        self._verify_estimator_stability()
        self.x_hat: NDArray[np.float64] = np.zeros(5, dtype=np.float64)

    def _verify_estimator_stability(self) -> None:
        eigs = np.linalg.eigvals(self.F - self.L @ self.H)
        max_mag = float(np.max(np.abs(eigs)))
        if max_mag >= 1.0:
            raise RuntimeError(f"Kalman estimator is not Schur-stable (max |pole|={max_mag:.4g}).")

    def observer_poles(self) -> NDArray[np.complex128]:
        return np.asarray(np.linalg.eigvals(self.F - self.L @ self.H), dtype=np.complex128)

    def reset(self) -> None:
        self.x_hat = np.zeros(5, dtype=np.float64)

    def step(self, measurement: SensorReading | NDArray[np.float64], prev_force_n: float) -> NDArray[np.float64]:
        """Predict with previous control input and correct with current IMU + encoder sample."""
        y = (
            measurement.as_array()
            if isinstance(measurement, SensorReading)
            else np.asarray(measurement, dtype=np.float64).reshape(3)
        )
        x_pred = self.F @ self.x_hat + self.G[:, 0] * float(prev_force_n)
        innovation = y - self.H @ x_pred
        self.x_hat = x_pred + self.L @ innovation
        return self.x_hat.copy()

    @property
    def estimated_state(self) -> NDArray[np.float64]:
        """Return estimated 4-state physical vector ``[p, p_dot, theta, theta_dot]``."""
        return self.x_hat[:4].copy()

    @property
    def estimated_gyro_bias(self) -> float:
        """Return online estimated gyroscope bias in rad/s."""
        return float(self.x_hat[4])


class LQGController:
    """Output-feedback LQG controller: 5-state Kalman Filter + discrete ZOH LQR."""

    def __init__(self, estimator: StateKalmanFilter, lqr: LQRController) -> None:
        self.estimator = estimator
        self.lqr = lqr
        self._last_command_n = 0.0

    def reset(self) -> None:
        self.estimator.reset()
        self.lqr.reset()
        self._last_command_n = 0.0

    def step(self, reading: SensorReading) -> float:
        """Fuse new sensor sample and return saturated horizontal wheel force (N)."""
        self.estimator.step(reading, self._last_command_n)
        cmd = self.lqr.compute_control(self.estimator.estimated_state)
        self._last_command_n = cmd
        return cmd
