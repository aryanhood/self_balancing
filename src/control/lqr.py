"""Continuous-time and discrete-time LQR controllers via algebraic Riccati synthesis."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg


class LQRController:
    """Full-state LQR feedback controller ``u = clip(-K @ x, u_min, u_max)``.

    Supports both continuous-time CARE synthesis (default) and zero-order-hold
    discrete-time DARE synthesis via ``LQRController.discrete(...)``.
    """

    def __init__(
        self,
        A: ArrayLike,
        B: ArrayLike,
        Q: ArrayLike,
        R: ArrayLike,
        output_limits: Sequence[float] = (-15.0, 15.0),
        *,
        discrete: bool = False,
    ) -> None:
        self.A: NDArray[np.float64] = np.asarray(A, dtype=np.float64)
        self.B: NDArray[np.float64] = np.asarray(B, dtype=np.float64)
        self.Q: NDArray[np.float64] = np.asarray(Q, dtype=np.float64)
        self.R: NDArray[np.float64] = np.asarray(R, dtype=np.float64)
        self.output_limits = (float(output_limits[0]), float(output_limits[1]))
        self.is_discrete = discrete
        self._verify_controllability()
        self.K: NDArray[np.float64] = self.compute_gain()
        self._verify_stability()

    def _verify_controllability(self) -> None:
        n = self.A.shape[0]
        ctrb = np.hstack([np.linalg.matrix_power(self.A, i) @ self.B for i in range(n)])
        rank = int(np.linalg.matrix_rank(ctrb))
        if rank < n:
            raise ValueError(
                f"Linearized plant is not fully controllable (rank {rank} < {n}); "
                "cannot synthesize stabilizing full-state LQR gain."
            )

    def compute_gain(self) -> NDArray[np.float64]:
        """Solve CARE or DARE for optimal state-feedback gain ``K``."""
        if self.is_discrete:
            P = np.asarray(
                linalg.solve_discrete_are(self.A, self.B, self.Q, self.R),
                dtype=np.float64,
            )
            return np.asarray(
                np.linalg.solve(self.R + self.B.T @ P @ self.B, self.B.T @ P @ self.A),
                dtype=np.float64,
            )
        P = np.asarray(
            linalg.solve_continuous_are(self.A, self.B, self.Q, self.R),
            dtype=np.float64,
        )
        return np.asarray(np.linalg.solve(self.R, self.B.T @ P), dtype=np.float64)

    def _verify_stability(self) -> None:
        poles = self.closed_loop_poles()
        if self.is_discrete:
            max_mag = float(np.max(np.abs(poles)))
            if max_mag >= 1.0:
                raise RuntimeError(
                    f"Synthesized discrete LQR gain is not Schur-stable (max |pole|={max_mag:.4g})."
                )
        else:
            max_real = float(np.max(np.real(poles)))
            if max_real >= 0.0:
                raise RuntimeError(
                    f"Synthesized LQR gain is not Hurwitz-stable (max Re(pole)={max_real:.4g})."
                )

    def closed_loop_poles(self) -> NDArray[np.complex128]:
        """Return eigenvalues of the closed-loop matrix ``A - B K``."""
        return np.asarray(np.linalg.eigvals(self.A - self.B @ self.K), dtype=np.complex128)

    @classmethod
    def from_config(
        cls,
        A: ArrayLike,
        B: ArrayLike,
        cfg: Mapping[str, Any],
        *,
        discrete: bool = False,
    ) -> LQRController:
        return cls(
            A=A,
            B=B,
            Q=cfg["Q"],
            R=cfg["R"],
            output_limits=cfg.get("output_limits", (-15.0, 15.0)),
            discrete=discrete,
        )

    @classmethod
    def discrete(
        cls,
        Ad: ArrayLike,
        Bd: ArrayLike,
        Q: ArrayLike,
        R: ArrayLike,
        output_limits: Sequence[float] = (-15.0, 15.0),
    ) -> LQRController:
        """Build a discrete-time ZOH LQR controller using DARE."""
        return cls(Ad, Bd, Q, R, output_limits=output_limits, discrete=True)

    def reset(self) -> None:
        """Stateless controller hook matching the PIDController interface."""

    def compute_control(self, state: Sequence[float] | NDArray[np.float64]) -> float:
        """Compute saturated horizontal wheel drive force (N) for the current state."""
        x = np.asarray(state, dtype=np.float64).reshape(-1, 1)
        raw_u = float(-(self.K @ x)[0, 0])
        return float(max(self.output_limits[0], min(self.output_limits[1], raw_u)))
