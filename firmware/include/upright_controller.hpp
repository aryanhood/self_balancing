#pragma once

#include <algorithm>
#include <array>
#include <cmath>

namespace upright {

struct SensorSample {
    double encoder_pos_m = 0.0;
    double accel_theta_rad = 0.0;
    double gyro_rate_rad_s = 0.0;
};

struct Estimate {
    double position_m = 0.0;
    double velocity_m_s = 0.0;
    double tilt_rad = 0.0;
    double tilt_rate_rad_s = 0.0;
    double gyro_bias_rad_s = 0.0;
};

/**
 * Zero-allocation 100 Hz 5-state Kalman Filter + Discrete ZOH LQR controller.
 *
 * Designed for deterministic microcontroller ISRs (STM32 / ESP32) or ROS 2
 * real-time control loops. Uses steady-state DARE gains precomputed from
 * config/plant.json and config/lqr.json (no dynamic memory or matrix inversions
 * at runtime).
 */
class LqgBalanceController {
public:
    static constexpr double kForceLimitN = 15.0;
    static constexpr double kSampleTimeS = 0.01;

    static constexpr std::array<double, 4> kLqrGain = {
        -2.162916357083,
        -4.951537582100,
        -55.181309314078,
        -10.580087191400,
    };

    static constexpr std::array<std::array<double, 5>, 5> kF = {{
        {1.0, 0.009992112448, -0.000128773080, 0.000002195862, 0.0},
        {0.0, 0.998423164822, -0.025727401657, 0.000395740715, 0.0},
        {0.0, 0.000019690073, 1.001545921184, 0.009973638139, 0.0},
        {0.0, 0.003933853464, 0.308921979501, 0.995247817626, 0.0},
        {0.0, 0.0, 0.0, 0.0, 1.0},
    }};

    static constexpr std::array<double, 5> kG = {
        0.000052583682,
        0.010512234520,
        -0.000131267156,
        -0.026225689762,
        0.0,
    };

    static constexpr std::array<std::array<double, 3>, 5> kL = {{
        {0.932508599856, -0.000004341466, 0.000003449801},
        {18.222589407734, -0.007037663721, 0.003828265659},
        {-0.000976829787, 0.196895725599, 0.000760715583},
        {0.001498729855, 0.135704398277, 0.970474443687},
        {0.000657395505, -0.133591299435, 0.000091883860},
    }};

    void reset() noexcept {
        x_hat_.fill(0.0);
        last_cmd_n_ = 0.0;
    }

    /**
     * Run one 100 Hz predict-update-control cycle.
     * Returns saturated horizontal wheel drive force in Newtons [-15, +15].
     */
    double step(const SensorSample& sample) noexcept {
        std::array<double, 5> x_pred{};
        for (std::size_t i = 0; i < 5; ++i) {
            double acc = kG[i] * last_cmd_n_;
            for (std::size_t j = 0; j < 5; ++j) {
                acc += kF[i][j] * x_hat_[j];
            }
            x_pred[i] = acc;
        }

        // Measurement model H * x_pred = [p, theta, theta_dot + gyro_bias]
        const std::array<double, 3> innov = {
            sample.encoder_pos_m - x_pred[0],
            sample.accel_theta_rad - x_pred[2],
            sample.gyro_rate_rad_s - (x_pred[3] + x_pred[4]),
        };

        for (std::size_t i = 0; i < 5; ++i) {
            x_hat_[i] = x_pred[i] + kL[i][0] * innov[0] + kL[i][1] * innov[1] + kL[i][2] * innov[2];
        }

        double raw_u = 0.0;
        for (std::size_t i = 0; i < 4; ++i) {
            raw_u -= kLqrGain[i] * x_hat_[i];
        }

        last_cmd_n_ = std::clamp(raw_u, -kForceLimitN, kForceLimitN);
        return last_cmd_n_;
    }

    Estimate estimate() const noexcept {
        return Estimate{x_hat_[0], x_hat_[1], x_hat_[2], x_hat_[3], x_hat_[4]};
    }

    double last_command_n() const noexcept { return last_cmd_n_; }

private:
    std::array<double, 5> x_hat_{};
    double last_cmd_n_ = 0.0;
};

}  // namespace upright
