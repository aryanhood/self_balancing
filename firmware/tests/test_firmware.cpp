// Self-contained test suite for the firmware layer (no external framework).

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

#include "upright_controller.hpp"
#include "upright_hardware.hpp"
#include "upright_plant.hpp"

namespace {

struct TestCase {
    const char* name;
    std::function<void()> body;
};

std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Register {
    Register(const char* name, std::function<void()> body) { registry().push_back({name, std::move(body)}); }
};

struct Failure {
    std::string message;
};

#define TEST(name)                                         \
    void name();                                           \
    const Register reg_##name{#name, name};                \
    void name()

#define EXPECT(cond)                                                                            \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            throw Failure{std::string(__FILE__) + ":" + std::to_string(__LINE__) + "  " #cond}; \
        }                                                                                       \
    } while (0)

constexpr double kDeg = 3.14159265358979323846 / 180.0;
const upright::State kShove{0.0, 0.0, 0.15, 0.0};

upright::HardwareConfig ideal_sensors() {
    upright::HardwareConfig cfg;
    cfg.encoder_ticks_per_m = 0.0;
    cfg.accel_sigma_rad = 0.0;
    cfg.gyro_sigma_rad_s = 0.0;
    cfg.gyro_bias_rad_s = 0.0;
    cfg.motor_deadband_n = 0.0;
    return cfg;
}

// ---------------------------------------------------------------- plant

TEST(plant_upright_is_an_equilibrium) {
    const upright::Plant plant;
    const auto x = plant.step({0.0, 0.0, 0.0, 0.0}, 0.0, 0.01);
    for (double v : x) EXPECT(std::fabs(v) < 1e-15);
}

TEST(plant_is_open_loop_unstable) {
    const upright::Plant plant;
    upright::State x{0.0, 0.0, 0.01, 0.0};
    for (int k = 0; k < 100; ++k) x = plant.step(x, 0.0, 0.01);
    EXPECT(x[2] > 0.1);  // a 0.6 degree lean grows by an order of magnitude in 1 s
}

TEST(plant_force_is_saturated) {
    const upright::Plant plant;
    const auto a = plant.derivatives({0, 0, 0, 0}, 1e6);
    const auto b = plant.derivatives({0, 0, 0, 0}, plant.params().force_limit_n);
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT(a[i] == b[i]);
}

TEST(plant_rk4_converges_at_fourth_order) {
    const upright::Plant plant;
    const upright::State x0{0.0, 0.2, 0.1, -0.3};
    auto integrate = [&](int n) {
        upright::State x = x0;
        const double h = 0.2 / n;
        for (int k = 0; k < n; ++k) x = plant.step(x, 1.0, h);
        return x[2];
    };
    const double reference = integrate(4096);
    const double e1 = std::fabs(integrate(8) - reference);
    const double e2 = std::fabs(integrate(16) - reference);
    EXPECT(e1 / e2 > 12.0);  // ideal ratio is 2^4 = 16
}

// ----------------------------------------------------------- controller

TEST(controller_is_quiet_at_rest) {
    upright::LqgBalanceController ctrl;
    ctrl.reset();
    for (int k = 0; k < 100; ++k) EXPECT(ctrl.step({}) == 0.0);
}

TEST(controller_output_respects_actuator_limit) {
    upright::LqgBalanceController ctrl;
    ctrl.reset();
    upright::SensorSample s{};
    s.accel_theta_rad = 1.0;
    s.gyro_rate_rad_s = 5.0;
    for (int k = 0; k < 50; ++k) {
        const double u = ctrl.step(s);
        EXPECT(std::fabs(u) <= upright::LqgBalanceController::kForceLimitN);
    }
}

TEST(controller_pushes_toward_the_lean) {
    upright::LqgBalanceController ctrl;
    ctrl.reset();
    upright::SensorSample s{};
    s.accel_theta_rad = 0.05;
    EXPECT(ctrl.step(s) > 0.0);  // drive the wheels under the falling body
}

TEST(controller_is_deterministic_after_reset) {
    upright::LqgBalanceController ctrl;
    upright::HardwareModel<1> hw_a({}, 7), hw_b({}, 7);
    const upright::Plant plant;
    ctrl.reset();
    const auto a = upright::simulate(plant, hw_a, ctrl, kShove, 2.0);
    ctrl.reset();
    const auto b = upright::simulate(plant, hw_b, ctrl, kShove, 2.0);
    EXPECT(a.final_tilt_rad == b.final_tilt_rad);
    EXPECT(a.effort_n2 == b.effort_n2);
}

// ---------------------------------------------------------- closed loop

TEST(closed_loop_recovers_with_ideal_sensors) {
    const upright::Plant plant;
    upright::HardwareModel<0> hw(ideal_sensors());
    upright::LqgBalanceController ctrl;
    ctrl.reset();
    const auto m = upright::simulate(plant, hw, ctrl, kShove, 6.0);
    EXPECT(!m.fell);
    EXPECT(std::fabs(m.final_tilt_rad) < 0.5 * kDeg);
    EXPECT(std::fabs(m.final_position_m) < 0.1);
}

TEST(closed_loop_recovers_with_noisy_delayed_hardware) {
    const upright::Plant plant;
    upright::HardwareModel<1> hw;
    upright::LqgBalanceController ctrl;
    ctrl.reset();
    const auto m = upright::simulate(plant, hw, ctrl, kShove, 6.0);
    EXPECT(!m.fell);
    EXPECT(m.peak_tilt_rad < 12.0 * kDeg);
    EXPECT(std::fabs(m.final_tilt_rad) < 1.5 * kDeg);
    EXPECT(std::fabs(m.final_position_m) < 0.25);
}

TEST(closed_loop_learns_gyro_bias) {
    const upright::Plant plant;
    upright::HardwareConfig cfg;
    cfg.gyro_bias_rad_s = 0.05;
    upright::HardwareModel<1> hw(cfg);
    upright::LqgBalanceController ctrl;
    ctrl.reset();
    const auto m = upright::simulate(plant, hw, ctrl, {0, 0, 0, 0}, 8.0);
    EXPECT(!m.fell);
    EXPECT(std::fabs(m.final_bias_estimate - cfg.gyro_bias_rad_s) < 0.015);
}

TEST(closed_loop_tolerates_model_mismatch) {
    for (double scale : {0.75, 1.0, 1.35}) {
        upright::PlantParams p;
        p.body_mass_kg *= scale;
        const upright::Plant plant(p);
        upright::HardwareModel<2> hw;  // 20 ms transport delay
        upright::LqgBalanceController ctrl;
        ctrl.reset();
        const auto m = upright::simulate(plant, hw, ctrl, kShove, 6.0);
        EXPECT(!m.fell);
        EXPECT(std::fabs(m.final_tilt_rad) < 2.0 * kDeg);
    }
}

TEST(hardware_delay_line_shifts_commands) {
    upright::HardwareConfig cfg = ideal_sensors();
    upright::HardwareModel<3> hw(cfg);
    const double in[] = {1.0, 2.0, 3.0, 4.0, 5.0};
    const double expected[] = {0.0, 0.0, 0.0, 1.0, 2.0};
    for (int k = 0; k < 5; ++k) EXPECT(hw.actuate(in[k]) == expected[k]);
}

TEST(hardware_deadband_swallows_small_commands) {
    upright::HardwareModel<0> hw;
    EXPECT(hw.actuate(0.2) == 0.0);
    EXPECT(hw.actuate(-0.2) == 0.0);
    EXPECT(hw.actuate(0.3) == 0.3);
}

TEST(rng_normal_has_expected_moments) {
    upright::Rng rng(123);
    constexpr int n = 200000;
    double sum = 0.0, sum_sq = 0.0;
    for (int i = 0; i < n; ++i) {
        const double v = rng.normal(0.0, 2.0);
        sum += v;
        sum_sq += v * v;
    }
    const double mean = sum / n;
    const double var = sum_sq / n - mean * mean;
    EXPECT(std::fabs(mean) < 0.02);
    EXPECT(std::fabs(var - 4.0) < 0.05);
}

}  // namespace

int main() {
    int failed = 0;
    for (const auto& t : registry()) {
        try {
            t.body();
            std::printf("  pass  %s\n", t.name);
        } catch (const Failure& f) {
            ++failed;
            std::printf("  FAIL  %s\n        %s\n", t.name, f.message.c_str());
        }
    }
    std::printf("\n%zu tests, %d failed\n", registry().size(), failed);
    return failed == 0 ? 0 : 1;
}
