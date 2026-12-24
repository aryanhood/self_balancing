import { ArrowLeft, ArrowRight, FlaskConical, Github, Pause, Play, RotateCcw, Sliders } from "lucide-react";
import { type ReactElement, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { RobotCanvas } from "./components/RobotCanvas";
import {
  DEFAULT_LQR_K,
  DEFAULT_PID_CONFIG,
  FORCE_LIMIT_N,
  LQGController,
  PIDController,
  PLANT_PARAMS,
  SensorNoiseSim,
  type StateVec,
  TIP_LIMIT_RAD,
  TS,
  computeLqrControl,
  runStandardBenchmark,
  solveCareGain,
  stepPlant,
} from "./lib/physics";

type Tab = "race" | "sandbox" | "lab";

const PUSH_STRENGTHS = [
  { id: "gentle", label: "Tap (4°)", rad: (4 * Math.PI) / 180 },
  { id: "lab", label: "Impulse (8.6°)", rad: 0.15 },
  { id: "hard", label: "Hard Shove (14°)", rad: 0.25 },
] as const;

export default function App(): ReactElement {
  const [tab, setTab] = useState<Tab>("race");

  // --- Side-by-Side Comparison state ---
  const [raceRunning, setRaceRunning] = useState(true);
  const [hardwareMode, setHardwareMode] = useState(false);
  const [pushStrength, setPushStrength] = useState<(typeof PUSH_STRENGTHS)[number]["id"]>("lab");
  const [racePushPulse, setRacePushPulse] = useState<-1 | 0 | 1>(0);

  const racePidRef = useRef(new PIDController(DEFAULT_PID_CONFIG, TS));
  const raceLqgRef = useRef(new LQGController());
  const racePidSensorsRef = useRef(new SensorNoiseSim(42));
  const raceLqgSensorsRef = useRef(new SensorNoiseSim(42));
  const raceStateRef = useRef<{
    t: number;
    pidX: StateVec;
    lqrX: StateVec;
    pidU: number;
    lqrU: number;
    pidEnergy: number;
    lqrEnergy: number;
    estGyroBias: number;
  }>({
    t: 0,
    pidX: [0, 0, 0.15, 0],
    lqrX: [0, 0, 0.15, 0],
    pidU: 0,
    lqrU: 0,
    pidEnergy: 0,
    lqrEnergy: 0,
    estGyroBias: 0,
  });
  const [raceSnap, setRaceSnap] = useState(() => ({
    t: 0,
    pidX: [0, 0, 0.15, 0] as StateVec,
    lqrX: [0, 0, 0.15, 0] as StateVec,
    pidU: 0,
    lqrU: 0,
    pidEnergy: 0,
    lqrEnergy: 0,
    estGyroBias: 0,
  }));

  const pushBothRobots = useCallback(
    (dir: -1 | 1) => {
      const mag = PUSH_STRENGTHS.find((p) => p.id === pushStrength)?.rad ?? 0.15;
      const delta = dir * mag;
      const st = raceStateRef.current;
      st.pidX = [st.pidX[0], st.pidX[1], st.pidX[2] + delta, st.pidX[3]];
      st.lqrX = [st.lqrX[0], st.lqrX[1], st.lqrX[2] + delta, st.lqrX[3]];
      setRacePushPulse(dir);
      window.setTimeout(() => setRacePushPulse(0), 260);
    },
    [pushStrength],
  );

  const resetRace = useCallback(() => {
    racePidRef.current.reset();
    raceLqgRef.current.reset();
    racePidSensorsRef.current.reset(42);
    raceLqgSensorsRef.current.reset(42);
    raceStateRef.current = {
      t: 0,
      pidX: [0, 0, 0, 0],
      lqrX: [0, 0, 0, 0],
      pidU: 0,
      lqrU: 0,
      pidEnergy: 0,
      lqrEnergy: 0,
      estGyroBias: 0,
    };
    setRaceSnap({ ...raceStateRef.current });
  }, []);

  useEffect(() => {
    if (tab !== "race" || !raceRunning) return;
    const id = window.setInterval(() => {
      const st = raceStateRef.current;
      for (let i = 0; i < 2; i += 1) {
        const pidTipped = Math.abs(st.pidX[2]) > TIP_LIMIT_RAD;
        const lqrTipped = Math.abs(st.lqrX[2]) > TIP_LIMIT_RAD;

        if (!pidTipped) {
          if (hardwareMode) {
            const sample = racePidSensorsRef.current.sample(st.pidX);
            const uCmd = racePidRef.current.computeControl([
              sample.encoderPosM,
              0,
              sample.accelThetaRad,
              sample.gyroRateRadS,
            ]);
            const uActual = racePidSensorsRef.current.applyActuator(uCmd);
            st.pidX = stepPlant(st.pidX, uActual, TS);
            st.pidU = uActual;
            st.pidEnergy += uCmd * uCmd;
          } else {
            const uPid = racePidRef.current.computeControl(st.pidX);
            st.pidX = stepPlant(st.pidX, uPid, TS);
            st.pidU = uPid;
            st.pidEnergy += uPid * uPid;
          }
        }
        if (!lqrTipped) {
          if (hardwareMode) {
            const sample = raceLqgSensorsRef.current.sample(st.lqrX);
            const uCmd = raceLqgRef.current.step(sample);
            const uActual = raceLqgSensorsRef.current.applyActuator(uCmd);
            st.lqrX = stepPlant(st.lqrX, uActual, TS);
            st.lqrU = uActual;
            st.lqrEnergy += uCmd * uCmd;
            st.estGyroBias = raceLqgRef.current.estimatedGyroBias;
          } else {
            const uLqr = computeLqrControl(st.lqrX, DEFAULT_LQR_K);
            st.lqrX = stepPlant(st.lqrX, uLqr, TS);
            st.lqrU = uLqr;
            st.lqrEnergy += uLqr * uLqr;
            st.estGyroBias = 0;
          }
        }
        st.t += TS;
      }

      setRaceSnap({
        ...st,
        pidX: [...st.pidX] as StateVec,
        lqrX: [...st.lqrX] as StateVec,
      });
    }, 20);
    return () => window.clearInterval(id);
  }, [tab, raceRunning, hardwareMode]);

  // --- Interactive Sandbox state ---
  const [sbController, setSbController] = useState<"lqr" | "pid">("lqr");
  const [sbKp, setSbKp] = useState(DEFAULT_PID_CONFIG.kp);
  const [sbKd, setSbKd] = useState(DEFAULT_PID_CONFIG.kd);
  const [sbBalanceWeight, setSbBalanceWeight] = useState(1000);
  const [sbControlR, setSbControlR] = useState(1.0);
  const [sbGusts, setSbGusts] = useState(false);
  const [sbPulse, setSbPulse] = useState<-1 | 0 | 1>(0);

  const customLqrK = useMemo(() => solveCareGain(sbBalanceWeight, sbControlR), [sbBalanceWeight, sbControlR]);
  const sbPidRef = useRef(new PIDController(DEFAULT_PID_CONFIG, TS));
  const sbStateRef = useRef<{ t: number; x: StateVec; u: number }>({
    t: 0,
    x: [0, 0, 0.12, 0],
    u: 0,
  });
  const [sbSnap, setSbSnap] = useState(() => ({
    t: 0,
    x: [0, 0, 0.12, 0] as StateVec,
    u: 0,
  }));

  useEffect(() => {
    sbPidRef.current.kp = sbKp;
    sbPidRef.current.kd = sbKd;
  }, [sbKp, sbKd]);

  const shoveSandbox = useCallback((dir: -1 | 1) => {
    const st = sbStateRef.current;
    st.x = [st.x[0], st.x[1], st.x[2] + dir * 0.14, st.x[3]];
    setSbPulse(dir);
    window.setTimeout(() => setSbPulse(0), 260);
  }, []);

  const resetSandbox = useCallback(() => {
    sbPidRef.current.reset();
    sbStateRef.current = { t: 0, x: [0, 0, 0, 0], u: 0 };
    setSbSnap({ t: 0, x: [0, 0, 0, 0], u: 0 });
  }, []);

  useEffect(() => {
    if (tab !== "sandbox") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "ArrowLeft") shoveSandbox(-1);
      if (e.key === "ArrowRight") shoveSandbox(1);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [tab, shoveSandbox]);

  useEffect(() => {
    if (tab !== "sandbox") return;
    let gustTick = 0;
    const id = window.setInterval(() => {
      const st = sbStateRef.current;
      const tipped = Math.abs(st.x[2]) > TIP_LIMIT_RAD;
      for (let i = 0; i < 2; i += 1) {
        if (!tipped) {
          const u =
            sbController === "lqr"
              ? computeLqrControl(st.x, customLqrK)
              : sbPidRef.current.computeControl(st.x);
          st.x = stepPlant(st.x, u, TS);
          st.u = u;
        }
        st.t += TS;
      }
      gustTick += 1;
      if (sbGusts && !tipped && gustTick % 95 === 0) {
        const dir: -1 | 1 = gustTick % 190 === 0 ? -1 : 1;
        st.x = [st.x[0], st.x[1], st.x[2] + dir * 0.12, st.x[3]];
        setSbPulse(dir);
        window.setTimeout(() => setSbPulse(0), 220);
      }

      setSbSnap({ t: st.t, x: [...st.x] as StateVec, u: st.u });
    }, 20);
    return () => window.clearInterval(id);
  }, [tab, sbController, customLqrK, sbGusts]);

  // --- 6-Second Lab Benchmark ---
  const labResult = useMemo(() => runStandardBenchmark(), []);

  return (
    <div className="min-h-screen bg-[#F9F8F4] text-[#141413]">
      <header className="sticky top-0 z-20 border-b border-[#E5E2D9] bg-white/95 backdrop-blur">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#EA580C] text-white shadow-xs">
              <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" aria-hidden="true">
                <line
                  x1="12"
                  y1="5"
                  x2="12"
                  y2="16"
                  stroke="currentColor"
                  strokeWidth="2.5"
                  strokeLinecap="round"
                />
                <circle cx="12" cy="17.5" r="3.5" fill="currentColor" />
              </svg>
            </div>
            <div>
              <h1 className="font-display text-lg font-bold tracking-tight text-[#141413]">Upright</h1>
              <p className="text-xs text-stone-500">
                Nonlinear RK4 two-wheeled balancing robot · Classic PID vs. Full-State LQR
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <nav
              aria-label="Workspace modes"
              className="flex flex-wrap rounded-xl border border-[#E5E2D9] bg-[#F9F8F4] p-1 text-xs"
            >
              <button
                type="button"
                onClick={() => setTab("race")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
                  tab === "race" ? "bg-white text-[#EA580C] shadow-xs" : "text-stone-600 hover:text-stone-900"
                }`}
              >
                Live Compare
              </button>
              <button
                type="button"
                onClick={() => setTab("sandbox")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
                  tab === "sandbox"
                    ? "bg-white text-[#EA580C] shadow-xs"
                    : "text-stone-600 hover:text-stone-900"
                }`}
              >
                <Sliders className="h-3.5 w-3.5" />
                Tune Gains
              </button>
              <button
                type="button"
                onClick={() => setTab("lab")}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3.5 py-1.5 font-semibold transition ${
                  tab === "lab" ? "bg-white text-[#EA580C] shadow-xs" : "text-stone-600 hover:text-stone-900"
                }`}
              >
                <FlaskConical className="h-3.5 w-3.5" />
                6s Benchmark
              </button>
            </nav>

            <a
              href="https://github.com/aryanhood/self_balancing"
              target="_blank"
              rel="noreferrer"
              aria-label="GitHub repository"
              className="rounded-lg border border-[#E5E2D9] bg-white p-2 text-stone-500 transition hover:border-stone-300 hover:text-stone-900"
            >
              <Github className="h-4 w-4" />
            </a>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl px-4 py-6 sm:px-6">
        {tab === "race" && (
          <div className="space-y-5">
            {/* Push Control Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#E5E2D9] bg-white p-4 shadow-xs">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => pushBothRobots(-1)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#EA580C] px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-orange-700"
                >
                  <ArrowLeft className="h-3.5 w-3.5" />
                  Push Left
                </button>
                <button
                  type="button"
                  onClick={() => pushBothRobots(1)}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-[#EA580C] px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-orange-700"
                >
                  Push Right
                  <ArrowRight className="h-3.5 w-3.5" />
                </button>

                <div className="ml-1 flex flex-wrap rounded-lg border border-[#E5E2D9] bg-[#F9F8F4] p-0.5 text-xs">
                  {PUSH_STRENGTHS.map((p) => (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => setPushStrength(p.id)}
                      className={`rounded-md px-2.5 py-1 font-medium ${
                        pushStrength === p.id
                          ? "bg-white text-stone-900 shadow-xs"
                          : "text-stone-500 hover:text-stone-900"
                      }`}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => {
                    setHardwareMode((m) => !m);
                    resetRace();
                  }}
                  className={`rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                    hardwareMode
                      ? "border-teal-600 bg-teal-50 text-teal-800"
                      : "border-[#E5E2D9] bg-[#F9F8F4] text-stone-700 hover:bg-white"
                  }`}
                >
                  {hardwareMode ? "Sensors: Noisy IMU + 10ms Delay" : "Sensors: Ideal State"}
                </button>
                <button
                  type="button"
                  onClick={() => setRaceRunning((r) => !r)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E2D9] bg-[#F9F8F4] px-3 py-1.5 text-xs font-semibold text-stone-700 hover:bg-white"
                >
                  {raceRunning ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
                  {raceRunning ? "Pause" : "Resume"}
                </button>
                <button
                  type="button"
                  onClick={resetRace}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E2D9] bg-[#F9F8F4] px-3 py-1.5 text-xs font-semibold text-stone-700 hover:bg-white"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Reset
                </button>
              </div>
            </div>

            {/* Two Robots Side by Side */}
            <div className="grid gap-4 lg:grid-cols-2">
              <RobotCanvas
                title="Classic PID Controller"
                subtitle={
                  hardwareMode
                    ? "Raw noisy IMU — drifts from gyro bias and wheel slip"
                    : "Tracks tilt only — catches the fall, drifts on floor"
                }
                accent="indigo"
                xMeters={raceSnap.pidX[0]}
                thetaRad={raceSnap.pidX[2]}
                uEffort={raceSnap.pidU}
                tipped={Math.abs(raceSnap.pidX[2]) > TIP_LIMIT_RAD}
                pushPulseDir={racePushPulse}
                onShove={pushBothRobots}
              />
              <RobotCanvas
                title={hardwareMode ? "Kalman LQG Controller" : "Optimal LQR Controller"}
                subtitle={
                  hardwareMode
                    ? "5-state Kalman filter tracks gyro bias + holds 0 m"
                    : "Balances tilt and position together with less power"
                }
                accent="teal"
                xMeters={raceSnap.lqrX[0]}
                thetaRad={raceSnap.lqrX[2]}
                uEffort={raceSnap.lqrU}
                tipped={Math.abs(raceSnap.lqrX[2]) > TIP_LIMIT_RAD}
                pushPulseDir={racePushPulse}
                onShove={pushBothRobots}
              />
            </div>

            {/* Clean Numeric Readout Strip */}
            <div className="grid gap-3 sm:grid-cols-3">
              <div className="rounded-xl border border-[#E5E2D9] bg-white px-4 py-3 text-xs shadow-xs">
                <div className="font-semibold text-stone-500">Wheel Drift from Start (0 m)</div>
                <div className="mt-1 flex items-baseline justify-between font-mono">
                  <span className="text-indigo-700">PID: {Math.abs(raceSnap.pidX[0]).toFixed(2)} m</span>
                  <span className="font-bold text-teal-700">
                    {hardwareMode ? "LQG" : "LQR"}: {Math.abs(raceSnap.lqrX[0]).toFixed(2)} m
                  </span>
                </div>
              </div>
              <div className="rounded-xl border border-[#E5E2D9] bg-white px-4 py-3 text-xs shadow-xs">
                <div className="font-semibold text-stone-500">Cumulative Motor Effort (Σu²)</div>
                <div className="mt-1 flex items-baseline justify-between font-mono">
                  <span className="text-indigo-700">PID: {raceSnap.pidEnergy.toFixed(0)}</span>
                  <span className="font-bold text-teal-700">
                    {hardwareMode ? "LQG" : "LQR"}: {raceSnap.lqrEnergy.toFixed(0)}
                  </span>
                </div>
              </div>
              <div className="rounded-xl border border-[#E5E2D9] bg-white px-4 py-3 text-xs shadow-xs">
                <div className="font-semibold text-stone-500">
                  {hardwareMode ? "Online Gyro Bias Estimate (True +0.030)" : "Plant & Actuator"}
                </div>
                <div className="mt-1 font-mono text-stone-700">
                  {hardwareMode
                    ? `${raceSnap.estGyroBias >= 0 ? "+" : ""}${raceSnap.estGyroBias.toFixed(4)} rad/s · 10 ms lag`
                    : `RK4 · 100 Hz · ±${FORCE_LIMIT_N.toFixed(0)} N limit`}
                </div>
              </div>
            </div>
          </div>
        )}

        {tab === "sandbox" && (
          <div className="grid gap-5 lg:grid-cols-[1.35fr_0.95fr]">
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-[#E5E2D9] bg-white p-3.5 shadow-xs">
                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => shoveSandbox(-1)}
                    className="inline-flex items-center gap-1 rounded-lg bg-[#EA580C] px-3 py-1.5 text-xs font-semibold text-white hover:bg-orange-700"
                  >
                    <ArrowLeft className="h-3.5 w-3.5" /> Shove Left
                  </button>
                  <button
                    type="button"
                    onClick={() => shoveSandbox(1)}
                    className="inline-flex items-center gap-1 rounded-lg bg-[#EA580C] px-3 py-1.5 text-xs font-semibold text-white hover:bg-orange-700"
                  >
                    Shove Right <ArrowRight className="h-3.5 w-3.5" />
                  </button>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setSbGusts((g) => !g)}
                    className={`rounded-lg border px-3 py-1.5 text-xs font-semibold ${
                      sbGusts
                        ? "border-orange-300 bg-orange-50 text-orange-800"
                        : "border-[#E5E2D9] bg-[#F9F8F4] text-stone-700"
                    }`}
                  >
                    {sbGusts ? "Periodic Gusts: ON" : "Periodic Gusts: OFF"}
                  </button>
                  <button
                    type="button"
                    onClick={resetSandbox}
                    className="inline-flex items-center gap-1 rounded-lg border border-[#E5E2D9] bg-[#F9F8F4] px-3 py-1.5 text-xs font-semibold text-stone-700 hover:bg-white"
                  >
                    <RotateCcw className="h-3.5 w-3.5" /> Reset
                  </button>
                </div>
              </div>

              <RobotCanvas
                title={sbController === "lqr" ? "Optimal LQR (Tunable)" : "Classic PID (Tunable)"}
                subtitle="Click either side of the arena or use ← / → arrow keys to apply a disturbance"
                accent={sbController === "lqr" ? "teal" : "indigo"}
                xMeters={sbSnap.x[0]}
                thetaRad={sbSnap.x[2]}
                uEffort={sbSnap.u}
                tipped={Math.abs(sbSnap.x[2]) > TIP_LIMIT_RAD}
                pushPulseDir={sbPulse}
                onShove={shoveSandbox}
              />
            </div>

            {/* Tuning Panel */}
            <div className="rounded-xl border border-[#E5E2D9] bg-white p-5 shadow-xs">
              <h2 className="font-display text-base font-bold text-[#141413]">Tune Controller Behavior</h2>
              <p className="mt-0.5 text-xs text-stone-500">
                Adjust LQR cost weights or PID gains directly on the nonlinear plant.
              </p>

              <div className="mt-4 flex rounded-xl border border-[#E5E2D9] bg-[#F9F8F4] p-1 text-xs">
                <button
                  type="button"
                  onClick={() => setSbController("lqr")}
                  className={`flex-1 rounded-lg py-1.5 font-semibold ${
                    sbController === "lqr" ? "bg-white text-teal-800 shadow-xs" : "text-stone-600"
                  }`}
                >
                  Optimal LQR
                </button>
                <button
                  type="button"
                  onClick={() => setSbController("pid")}
                  className={`flex-1 rounded-lg py-1.5 font-semibold ${
                    sbController === "pid" ? "bg-white text-indigo-800 shadow-xs" : "text-stone-600"
                  }`}
                >
                  Classic PID
                </button>
              </div>

              {sbController === "lqr" ? (
                <div className="mt-5 space-y-4">
                  <label className="block text-xs">
                    <div className="mb-1 flex justify-between font-medium text-stone-700">
                      <span>Tilt Weight (Q_theta)</span>
                      <span className="font-mono text-teal-700">{sbBalanceWeight}</span>
                    </div>
                    <input
                      type="range"
                      min={200}
                      max={2600}
                      step={100}
                      value={sbBalanceWeight}
                      onChange={(e) => setSbBalanceWeight(Number(e.target.value))}
                      className="w-full accent-teal-700"
                    />
                  </label>

                  <label className="block text-xs">
                    <div className="mb-1 flex justify-between font-medium text-stone-700">
                      <span>Control Penalty (R)</span>
                      <span className="font-mono text-teal-700">{sbControlR.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.2}
                      max={3.0}
                      step={0.2}
                      value={sbControlR}
                      onChange={(e) => setSbControlR(Number(e.target.value))}
                      className="w-full accent-teal-700"
                    />
                  </label>

                  <div className="rounded-lg border border-[#E5E2D9] bg-[#F9F8F4] p-3 font-mono text-[11px] text-stone-600">
                    K = [{customLqrK.map((v) => v.toFixed(2)).join(", ")}]
                  </div>
                </div>
              ) : (
                <div className="mt-5 space-y-4">
                  <label className="block text-xs">
                    <div className="mb-1 flex justify-between font-medium text-stone-700">
                      <span>Proportional Gain (Kp)</span>
                      <span className="font-mono text-indigo-700">{sbKp.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={20}
                      max={80}
                      step={1}
                      value={sbKp}
                      onChange={(e) => setSbKp(Number(e.target.value))}
                      className="w-full accent-indigo-600"
                    />
                  </label>

                  <label className="block text-xs">
                    <div className="mb-1 flex justify-between font-medium text-stone-700">
                      <span>Rate Damping (Kd)</span>
                      <span className="font-mono text-indigo-700">{sbKd.toFixed(1)}</span>
                    </div>
                    <input
                      type="range"
                      min={0.5}
                      max={8.0}
                      step={0.5}
                      value={sbKd}
                      onChange={(e) => setSbKd(Number(e.target.value))}
                      className="w-full accent-indigo-600"
                    />
                  </label>
                </div>
              )}

              <div className="mt-5 rounded-lg border border-[#E5E2D9] bg-[#F9F8F4] p-3 text-[11px] text-stone-600">
                <div className="font-semibold text-stone-700">Physical Plant</div>
                <div className="mt-1 font-mono">
                  M={PLANT_PARAMS.MBaseKg} kg · m={PLANT_PARAMS.mBodyKg} kg · l={PLANT_PARAMS.comHeightM} m ·
                  I={PLANT_PARAMS.bodyInertiaKgM2} kg·m²
                </div>
              </div>

              <button
                type="button"
                onClick={() => {
                  setSbKp(DEFAULT_PID_CONFIG.kp);
                  setSbKd(DEFAULT_PID_CONFIG.kd);
                  setSbBalanceWeight(1000);
                  setSbControlR(1.0);
                  resetSandbox();
                }}
                className="mt-4 w-full rounded-lg border border-[#E5E2D9] bg-[#F9F8F4] py-2 text-xs font-semibold text-stone-700 hover:bg-stone-100"
              >
                Restore Factory Defaults
              </button>
            </div>
          </div>
        )}

        {tab === "lab" && (
          <div className="space-y-5">
            <div className="rounded-xl border border-[#E5E2D9] bg-white p-5 shadow-xs">
              <h2 className="font-display text-base font-bold text-[#141413]">
                6-Second Disturbance Benchmark (0.15 rad Impulse at t = 1.0 s)
              </h2>
              <p className="mt-1 text-xs text-stone-500">
                Exact browser match to Python&apos;s coupled nonlinear RK4 simulation (600 steps at 100 Hz,
                ±15 N actuator limit).
              </p>

              <div className="mt-4 grid gap-3 sm:grid-cols-3">
                <div className="rounded-xl border border-teal-200 bg-teal-50/70 p-4">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-teal-800">
                    Less Wheel Drift
                  </div>
                  <div className="mt-1 font-mono text-2xl font-bold text-teal-900">
                    -{labResult.driftReductionPct.toFixed(1)}%
                  </div>
                  <div className="mt-0.5 text-xs text-teal-800">
                    LQR {labResult.lqr.finalPositionM.toFixed(3)} m vs PID{" "}
                    {labResult.pid.finalPositionM.toFixed(3)} m
                  </div>
                </div>

                <div className="rounded-xl border border-teal-200 bg-teal-50/70 p-4">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-teal-800">
                    Less Motor Effort
                  </div>
                  <div className="mt-1 font-mono text-2xl font-bold text-teal-900">
                    -{labResult.effortReductionPct.toFixed(1)}%
                  </div>
                  <div className="mt-0.5 text-xs text-teal-800">
                    LQR {labResult.lqr.sumUSq.toFixed(1)} vs PID {labResult.pid.sumUSq.toFixed(1)}
                  </div>
                </div>

                <div className="rounded-xl border border-[#E5E2D9] bg-[#F9F8F4] p-4">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-stone-500">
                    Peak Tilt Angle
                  </div>
                  <div className="mt-1 font-mono text-2xl font-bold text-stone-900">
                    {labResult.lqr.maxTiltDeg.toFixed(2)}°
                  </div>
                  <div className="mt-0.5 text-xs text-stone-500">
                    PID peak {labResult.pid.maxTiltDeg.toFixed(2)}° · both stay upright
                  </div>
                </div>
              </div>

              <div className="mt-5 overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead>
                    <tr className="border-b border-[#E5E2D9] text-[11px] uppercase tracking-wider text-stone-500">
                      <th className="py-2 pr-4 font-semibold">Controller</th>
                      <th className="py-2 pr-4 text-right font-semibold">Final Tilt (t = 6 s)</th>
                      <th className="py-2 pr-4 text-right font-semibold">Final Position</th>
                      <th className="py-2 pr-4 text-right font-semibold">Peak Tilt</th>
                      <th className="py-2 text-right font-semibold">Motor Effort (Σu²)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#EFECE6] font-mono">
                    <tr>
                      <td className="py-2.5 pr-4 font-sans font-semibold text-indigo-700">
                        Classic PID (Kp=45, Ki=5, Kd=2)
                      </td>
                      <td className="py-2.5 pr-4 text-right">{labResult.pid.finalThetaRad.toFixed(5)} rad</td>
                      <td className="py-2.5 pr-4 text-right">{labResult.pid.finalPositionM.toFixed(3)} m</td>
                      <td className="py-2.5 pr-4 text-right">{labResult.pid.maxTiltDeg.toFixed(2)}°</td>
                      <td className="py-2.5 text-right">{labResult.pid.sumUSq.toFixed(2)}</td>
                    </tr>
                    <tr className="bg-teal-50/40">
                      <td className="py-2.5 pr-4 font-sans font-semibold text-teal-800">
                        Optimal LQR (CARE rank-4)
                      </td>
                      <td className="py-2.5 pr-4 text-right">{labResult.lqr.finalThetaRad.toFixed(5)} rad</td>
                      <td className="py-2.5 pr-4 text-right font-bold text-teal-800">
                        {labResult.lqr.finalPositionM.toFixed(3)} m
                      </td>
                      <td className="py-2.5 pr-4 text-right">{labResult.lqr.maxTiltDeg.toFixed(2)}°</td>
                      <td className="py-2.5 text-right font-bold text-teal-800">
                        {labResult.lqr.sumUSq.toFixed(2)}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
