"""Realistic hardware sensor and actuator imperfections for closed-loop stress testing.

Models the physical impairments present on an embedded two-wheeled robot:
- Quantized quadrature wheel encoders
- Noisy accelerometer pitch estimate
- Noisy gyroscope rate with constant turn-on bias
- Discrete control-loop transport delay (1+ cycles)
- DC motor gearbox static-friction deadband
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class SensorConfig:
    """Noise, bias, quantization, and actuator impairment parameters."""

    encoder_ticks_per_m: float = 2000.0
    accel_sigma_rad: float = 0.015
    gyro_sigma_rad_s: float = 0.025
    gyro_bias_rad_s: float = 0.03
    delay_steps: int = 1
    motor_deadband_n: float = 0.25


@dataclass(frozen=True, slots=True)
class SensorReading:
    """One sample from wheel encoders and a 6-axis IMU."""

    encoder_pos_m: float
    accel_theta_rad: float
    gyro_rate_rad_s: float

    def as_array(self) -> NDArray[np.float64]:
        return np.array(
            [self.encoder_pos_m, self.accel_theta_rad, self.gyro_rate_rad_s],
            dtype=np.float64,
        )


class HardwareSensorModel:
    """Deterministic seeded hardware-in-the-loop sensor and actuator wrapper."""

    def __init__(self, config: SensorConfig | None = None, *, seed: int = 42) -> None:
        self.config = config or SensorConfig()
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        self._delay_queue: deque[float] = deque(
            [0.0] * max(0, self.config.delay_steps),
            maxlen=max(1, self.config.delay_steps) if self.config.delay_steps > 0 else None,
        )

    def reset(self, *, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(self._seed if seed is None else seed)
        self._delay_queue.clear()
        for _ in range(max(0, self.config.delay_steps)):
            self._delay_queue.append(0.0)

    def sample(self, true_state: NDArray[np.float64]) -> SensorReading:
        """Generate a noisy, quantized IMU + encoder reading from true physical state."""
        cfg = self.config
        ticks = cfg.encoder_ticks_per_m
        p_enc = round(float(true_state[0]) * ticks) / ticks if ticks > 0.0 else float(true_state[0])
        th_acc = float(true_state[2]) + float(self._rng.normal(0.0, cfg.accel_sigma_rad))
        gyro = (
            float(true_state[3])
            + cfg.gyro_bias_rad_s
            + float(self._rng.normal(0.0, cfg.gyro_sigma_rad_s))
        )
        return SensorReading(
            encoder_pos_m=p_enc,
            accel_theta_rad=th_acc,
            gyro_rate_rad_s=gyro,
        )

    def apply_actuator(self, commanded_force_n: float) -> float:
        """Apply control-loop transport delay and motor static-friction deadband."""
        if self.config.delay_steps > 0:
            delayed = self._delay_queue.popleft()
            self._delay_queue.append(float(commanded_force_n))
        else:
            delayed = float(commanded_force_n)
        if abs(delayed) < self.config.motor_deadband_n:
            return 0.0
        return delayed
