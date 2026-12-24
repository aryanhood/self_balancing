// Closed-loop demo: noisy IMU + encoder -> LQG controller -> nonlinear plant.
//
//   upright_example            prints a summary
//   upright_example --csv      streams t,position,velocity,tilt,rate,command

#include <cmath>
#include <cstdio>
#include <cstring>

#include "upright_controller.hpp"
#include "upright_hardware.hpp"
#include "upright_plant.hpp"

int main(int argc, char** argv) {
    const bool csv = argc > 1 && std::strcmp(argv[1], "--csv") == 0;

    const upright::Plant plant;
    upright::HardwareModel<1> hardware;  // 10 ms transport delay
    upright::LqgBalanceController controller;
    controller.reset();

    const upright::State shove{0.0, 0.0, 0.15, 0.0};

    if (csv) std::printf("t_s,position_m,velocity_m_s,tilt_rad,tilt_rate_rad_s,command_n\n");
    const auto metrics = upright::simulate(
        plant, hardware, controller, shove, 6.0, [csv](double t, const upright::State& x, double u) {
            if (csv) std::printf("%.2f,%.6f,%.6f,%.6f,%.6f,%.4f\n", t, x[0], x[1], x[2], x[3], u);
        });

    if (!csv) {
        constexpr double kRadToDeg = 57.29577951308232;
        std::printf("Recovery from a 0.15 rad shove (noisy sensors, 10 ms delay)\n");
        std::printf("  peak tilt        %7.2f deg\n", metrics.peak_tilt_rad * kRadToDeg);
        std::printf("  final tilt       %7.3f deg\n", metrics.final_tilt_rad * kRadToDeg);
        std::printf("  final position   %7.3f m\n", metrics.final_position_m);
        std::printf("  gyro bias est.   %7.4f rad/s (true 0.0300)\n", metrics.final_bias_estimate);
        std::printf("  effort           %7.1f N^2\n", metrics.effort_n2);
        std::printf("  result           %s\n", metrics.fell ? "FELL" : "upright");
    }
    return metrics.fell ? 1 : 0;
}
