"""Generate comparison figures from PID and LQR simulation CSV logs."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PLOTS_DIR = ROOT / "plots"


def load_log(path: Path) -> tuple[list[float], list[float], list[float], list[float]]:
    times: list[float] = []
    positions: list[float] = []
    angles: list[float] = []
    forces: list[float] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            times.append(float(row["t"]))
            positions.append(float(row["x"]))
            angles.append(float(row["theta"]))
            forces.append(float(row["u"]))
    return times, positions, angles, forces


def main() -> None:
    t_pid, x_pid, th_pid, u_pid = load_log(PLOTS_DIR / "pid_log.csv")
    t_lqr, x_lqr, th_lqr, u_lqr = load_log(PLOTS_DIR / "lqr_log.csv")

    fig, (ax_th, ax_x) = plt.subplots(2, 1, figsize=(7.5, 5.2), sharex=True)
    ax_th.plot(t_pid, [a * 180.0 / 3.141592653589793 for a in th_pid], label="PID", color="#4f46e5", lw=1.6)
    ax_th.plot(t_lqr, [a * 180.0 / 3.141592653589793 for a in th_lqr], label="LQR", color="#0d9488", lw=1.8)
    ax_th.axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax_th.set_ylabel("Tilt angle (deg)")
    ax_th.set_title("Disturbance Recovery (0.15 rad impulse at t = 1.0 s)")
    ax_th.legend(frameon=False)
    ax_th.grid(alpha=0.25)

    ax_x.plot(t_pid, x_pid, label="PID (drifts)", color="#4f46e5", lw=1.6)
    ax_x.plot(t_lqr, x_lqr, label="LQR (holds position)", color="#0d9488", lw=1.8)
    ax_x.axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax_x.set_xlabel("Time (s)")
    ax_x.set_ylabel("Wheel position (m)")
    ax_x.legend(frameon=False)
    ax_x.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "pid_vs_lqr_theta.png", dpi=150)
    plt.close(fig)

    fig_u, ax_u = plt.subplots(figsize=(7.5, 3.6))
    ax_u.plot(t_pid, u_pid, label="PID", color="#4f46e5", lw=1.6)
    ax_u.plot(t_lqr, u_lqr, label="LQR", color="#0d9488", lw=1.8)
    ax_u.axhline(0.0, color="#94a3b8", lw=0.8, ls="--")
    ax_u.set_xlabel("Time (s)")
    ax_u.set_ylabel("Wheel drive force (N)")
    ax_u.set_title("Actuator Control Effort (Saturated at ±15 N)")
    ax_u.legend(frameon=False)
    ax_u.grid(alpha=0.25)
    fig_u.tight_layout()
    fig_u.savefig(PLOTS_DIR / "pid_vs_lqr_u.png", dpi=150)
    plt.close(fig_u)
    print("Plots regenerated.")


if __name__ == "__main__":
    main()
