#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "upright_controller.hpp"
#include "upright_plant.hpp"

namespace upright {

/**
 * Small deterministic PRNG (xoshiro128+ seeded by splitmix64) with a
 * Box–Muller normal sampler. Reproducible across compilers, unlike
 * std::normal_distribution, which keeps test results identical in CI.
 */
class Rng {
public:
    explicit Rng(std::uint64_t seed = 42) noexcept { reseed(seed); }

    void reseed(std::uint64_t seed) noexcept {
        for (auto& word : s_) {
            seed += 0x9E3779B97F4A7C15ULL;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            word = static_cast<std::uint32_t>(z ^ (z >> 31));
        }
        has_spare_ = false;
    }

    /// Uniform in (0, 1].
    double uniform() noexcept {
        const std::uint32_t result = s_[0] + s_[3];
        const std::uint32_t t = s_[1] << 9;
        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];
        s_[2] ^= t;
        s_[3] = rotl(s_[3], 11);
        return (static_cast<double>(result >> 8) + 1.0) * (1.0 / 16777216.0);
    }

    double normal(double mean, double sigma) noexcept {
        if (has_spare_) {
            has_spare_ = false;
            return mean + sigma * spare_;
        }
        constexpr double kTwoPi = 6.283185307179586;
        const double r = std::sqrt(-2.0 * std::log(uniform()));
        const double phi = kTwoPi * uniform();
        spare_ = r * std::sin(phi);
        has_spare_ = true;
        return mean + sigma * r * std::cos(phi);
    }

private:
    static constexpr std::uint32_t rotl(std::uint32_t x, int k) noexcept {
        return (x << k) | (x >> (32 - k));
    }

    std::array<std::uint32_t, 4> s_{};
    double spare_ = 0.0;
    bool has_spare_ = false;
};

/// Sensor and actuator imperfections. Defaults mirror src/physics/sensors.py.
struct HardwareConfig {
    double encoder_ticks_per_m = 2000.0;
    double accel_sigma_rad = 0.015;
    double gyro_sigma_rad_s = 0.025;
    double gyro_bias_rad_s = 0.03;
    double motor_deadband_n = 0.25;
};

/**
 * Encoder quantization, IMU noise and bias, a fixed transport delay of
 * `DelaySteps` control periods, and motor static-friction deadband.
 * The delay line is a fixed-size ring buffer: no heap, O(1) per step.
 */
template <std::size_t DelaySteps = 1>
class HardwareModel {
public:
    explicit HardwareModel(const HardwareConfig& cfg = {}, std::uint64_t seed = 42) noexcept
        : cfg_(cfg), rng_(seed) {}

    SensorSample sample(const State& x) noexcept {
        SensorSample out{};
        const double ticks = cfg_.encoder_ticks_per_m;
        out.encoder_pos_m = ticks > 0.0 ? std::round(x[0] * ticks) / ticks : x[0];
        out.accel_theta_rad = x[2] + rng_.normal(0.0, cfg_.accel_sigma_rad);
        out.gyro_rate_rad_s = x[3] + cfg_.gyro_bias_rad_s + rng_.normal(0.0, cfg_.gyro_sigma_rad_s);
        return out;
    }

    double actuate(double commanded_n) noexcept {
        double applied = commanded_n;
        if constexpr (DelaySteps > 0) {
            applied = delay_[head_];
            delay_[head_] = commanded_n;
            head_ = (head_ + 1) % DelaySteps;
        }
        return std::fabs(applied) < cfg_.motor_deadband_n ? 0.0 : applied;
    }

private:
    HardwareConfig cfg_;
    Rng rng_;
    std::array<double, (DelaySteps > 0 ? DelaySteps : 1)> delay_{};
    std::size_t head_ = 0;
};

/// Summary of one closed-loop run.
struct RunMetrics {
    double peak_tilt_rad = 0.0;
    double final_tilt_rad = 0.0;
    double final_position_m = 0.0;
    double effort_n2 = 0.0;
    double final_bias_estimate = 0.0;
    bool fell = false;
};

/**
 * Closed-loop rollout: hardware model -> LQG controller -> plant.
 * `on_step(t, state, command)` is invoked every control period.
 */
template <std::size_t DelaySteps, typename OnStep>
RunMetrics simulate(const Plant& plant, HardwareModel<DelaySteps>& hw, LqgBalanceController& ctrl,
                    State x, double duration_s, OnStep&& on_step) {
    constexpr double kFallAngleRad = 0.7;
    const double dt = LqgBalanceController::kSampleTimeS;
    const auto steps = static_cast<std::size_t>(std::lround(duration_s / dt));

    RunMetrics m{};
    for (std::size_t k = 0; k < steps; ++k) {
        const double cmd = ctrl.step(hw.sample(x));
        x = plant.step(x, hw.actuate(cmd), dt);
        m.effort_n2 += cmd * cmd;
        m.peak_tilt_rad = std::fmax(m.peak_tilt_rad, std::fabs(x[2]));
        on_step(static_cast<double>(k + 1) * dt, x, cmd);
        if (std::fabs(x[2]) > kFallAngleRad) {
            m.fell = true;
            break;
        }
    }
    m.final_tilt_rad = x[2];
    m.final_position_m = x[0];
    m.final_bias_estimate = ctrl.estimate().gyro_bias_rad_s;
    return m;
}

template <std::size_t DelaySteps>
RunMetrics simulate(const Plant& plant, HardwareModel<DelaySteps>& hw, LqgBalanceController& ctrl,
                    const State& x0, double duration_s) {
    return simulate(plant, hw, ctrl, x0, duration_s, [](double, const State&, double) {});
}

}  // namespace upright
