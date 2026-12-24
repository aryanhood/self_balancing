#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace upright {

/// Physical parameters of the robot. Defaults mirror config/plant.json.
struct PlantParams {
    double base_mass_kg = 0.8;
    double body_mass_kg = 0.4;
    double com_height_m = 0.25;
    double body_inertia_kg_m2 = 0.015;
    double wheel_damping_n_s_m = 0.15;
    double pitch_damping_n_m_s_rad = 0.02;
    double gravity_m_s2 = 9.81;
    double force_limit_n = 15.0;
};

/// Full state: position (m), velocity (m/s), tilt (rad), tilt rate (rad/s).
using State = std::array<double, 4>;

/**
 * Nonlinear cart-pendulum dynamics, integrated with classical RK4.
 *
 * Header-only and allocation-free so the same model can drive host-side
 * tests and on-target hardware-in-the-loop rigs.
 */
class Plant {
public:
    constexpr Plant() = default;
    constexpr explicit Plant(const PlantParams& params) : p_(params) {}

    [[nodiscard]] constexpr const PlantParams& params() const noexcept { return p_; }

    [[nodiscard]] double clamp_force(double force_n) const noexcept {
        return std::clamp(force_n, -p_.force_limit_n, p_.force_limit_n);
    }

    [[nodiscard]] State derivatives(const State& x, double force_n) const noexcept {
        const double u = clamp_force(force_n);
        const double s = std::sin(x[2]);
        const double c = std::cos(x[2]);
        const double total_mass = p_.base_mass_kg + p_.body_mass_kg;
        const double ml = p_.body_mass_kg * p_.com_height_m;
        const double j_pivot = p_.body_inertia_kg_m2 + p_.body_mass_kg * p_.com_height_m * p_.com_height_m;
        const double denom = total_mass * j_pivot - (ml * c) * (ml * c);

        const double rhs_trans = u - p_.wheel_damping_n_s_m * x[1] + ml * x[3] * x[3] * s;
        const double rhs_rot = ml * p_.gravity_m_s2 * s - p_.pitch_damping_n_m_s_rad * x[3];

        const double p_ddot = (j_pivot * rhs_trans - ml * c * rhs_rot) / denom;
        const double theta_ddot = (-ml * c * rhs_trans + total_mass * rhs_rot) / denom;
        return {x[1], p_ddot, x[3], theta_ddot};
    }

    [[nodiscard]] State step(const State& x, double force_n, double dt_s) const noexcept {
        const double u = clamp_force(force_n);
        const State k1 = derivatives(x, u);
        const State k2 = derivatives(axpy(x, 0.5 * dt_s, k1), u);
        const State k3 = derivatives(axpy(x, 0.5 * dt_s, k2), u);
        const State k4 = derivatives(axpy(x, dt_s, k3), u);
        State out{};
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = x[i] + dt_s / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        return out;
    }

private:
    static State axpy(const State& x, double a, const State& y) noexcept {
        State out{};
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] = x[i] + a * y[i];
        }
        return out;
    }

    PlantParams p_{};
};

}  // namespace upright
