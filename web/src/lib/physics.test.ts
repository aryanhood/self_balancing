import { describe, expect, it } from "vitest";
import {
  DEFAULT_LQR_K,
  LQGController,
  SensorNoiseSim,
  type StateVec,
  TS,
  runStandardBenchmark,
  solveCareGain,
  stepPlant,
} from "./physics";

describe("Upright Nonlinear RK4 Physics & Python Parity", () => {
  it("matches exact Python nonlinear RK4 6-second impulse benchmark", () => {
    const res = runStandardBenchmark();

    expect(res.steps).toBe(600);
    expect(res.pid.finalPositionM).toBeCloseTo(0.602, 2);
    expect(res.pid.sumUSq).toBeCloseTo(494.71, 0);
    expect(res.pid.finalThetaRad).toBeCloseTo(-0.00057, 4);

    expect(res.lqr.finalPositionM).toBeCloseTo(0.026, 2);
    expect(res.lqr.sumUSq).toBeCloseTo(252.7, 0);
    expect(res.lqr.finalThetaRad).toBeCloseTo(0.00259, 4);

    expect(res.effortReductionPct).toBeCloseTo(48.9, 0);
    expect(res.driftReductionPct).toBeCloseTo(95.7, 0);
  });

  it("solves custom CARE gains cleanly on rank-4 plant without NaNs", () => {
    const defaultGain = solveCareGain(1000, 1.0);
    expect(defaultGain[2]).toBeCloseTo(DEFAULT_LQR_K[2], 6);

    const stifferGain = solveCareGain(2400, 0.6);
    expect(stifferGain[2]).toBeLessThan(DEFAULT_LQR_K[2]);
    expect(stifferGain.every((v) => Number.isFinite(v))).toBe(true);
  });

  it("stabilizes the nonlinear robot via 5-state Kalman LQG under noisy IMU, gyro bias, and 10 ms delay", () => {
    const lqg = new LQGController();
    const sensors = new SensorNoiseSim(42);
    let state: StateVec = [0, 0, 0, 0];
    let maxDeg = 0;

    for (let k = 0; k < 600; k += 1) {
      if (k === 100) {
        state = [state[0], state[1], state[2] + 0.15, state[3]];
      }
      const reading = sensors.sample(state);
      const cmd = lqg.step(reading);
      const actualForce = sensors.applyActuator(cmd);
      state = stepPlant(state, actualForce, TS);
      maxDeg = Math.max(maxDeg, Math.abs((state[2] * 180) / Math.PI));
    }

    expect(maxDeg).toBeLessThan(12);
    expect(Math.abs(state[2])).toBeLessThan(0.05);
    expect(Math.abs(state[0])).toBeLessThan(0.2);
    expect(Math.abs(lqg.estimatedGyroBias - 0.03)).toBeLessThan(0.015);
  });
});
