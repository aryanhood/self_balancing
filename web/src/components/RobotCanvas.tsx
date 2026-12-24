import type { ReactElement } from "react";
import { FORCE_LIMIT_N } from "../lib/physics";

interface RobotCanvasProps {
  title: string;
  subtitle: string;
  accent: "indigo" | "teal";
  xMeters: number;
  thetaRad: number;
  uEffort: number;
  tipped: boolean;
  pushPulseDir: -1 | 0 | 1;
  onShove?: (dir: -1 | 1) => void;
}

export function RobotCanvas({
  title,
  subtitle,
  accent,
  xMeters,
  thetaRad,
  uEffort,
  tipped,
  pushPulseDir,
  onShove,
}: RobotCanvasProps): ReactElement {
  const width = 460;
  const height = 250;
  const groundY = 196;
  const wheelRadius = 22;
  const wheelCenterY = groundY - wheelRadius;

  // Wrap horizontal travel softly across visible track (-2.5 m to +2.5 m)
  const wrappedX = ((((xMeters + 2.5) % 5) + 5) % 5) - 2.5;
  const pxPerM = 72;
  const robotCx = width / 2 + wrappedX * pxPerM;
  const thetaDeg = (thetaRad * 180) / Math.PI;
  const wheelSpinDeg = (xMeters / (2 * Math.PI * 0.1)) * 360;

  const accentHex = accent === "teal" ? "#0F766E" : "#4F46E5";
  const badgeCls =
    accent === "teal"
      ? "border-teal-200 bg-teal-50 text-teal-800"
      : "border-indigo-200 bg-indigo-50 text-indigo-800";

  const torquePct = Math.min(100, (Math.abs(uEffort) / FORCE_LIMIT_N) * 100);

  return (
    <div className="rounded-xl border border-[#E5E2D9] bg-white p-4 shadow-xs">
      <div className="mb-3 flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2">
            <h3 className="font-display text-sm font-bold text-[#141413]">{title}</h3>
            <span
              className={`rounded-full border px-2 py-0.5 font-mono text-[11px] font-semibold ${badgeCls}`}
            >
              {tipped ? "Tipped" : `${thetaDeg >= 0 ? "+" : ""}${thetaDeg.toFixed(1)}°`}
            </span>
          </div>
          <p className="mt-0.5 text-xs text-stone-500">{subtitle}</p>
        </div>

        <div className="flex items-center gap-4 text-right font-mono text-xs tabular-nums">
          <div>
            <div className="text-[10px] font-semibold uppercase text-stone-400">Position</div>
            <div className="font-semibold text-stone-800">
              {xMeters >= 0 ? "+" : ""}
              {xMeters.toFixed(2)} m
            </div>
          </div>
          <div>
            <div className="text-[10px] font-semibold uppercase text-stone-400">Drive</div>
            <div className="font-semibold text-stone-800">{uEffort.toFixed(1)} N</div>
          </div>
        </div>
      </div>

      <div className="relative overflow-hidden rounded-lg border border-[#E5E2D9] bg-[#F4F2EC]">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="h-56 w-full select-none"
          role="img"
          aria-label={`${title} robot balance simulation`}
        >
          {Array.from({ length: 12 }, (_, idx) => {
            const x = idx * 40 + 20;
            return (
              <line key={`gx-${x}`} x1={x} y1={0} x2={x} y2={groundY} stroke="#E8E4DA" strokeWidth="1" />
            );
          })}
          {[56, 106, 156].map((y) => (
            <line key={`gy-${y}`} x1={0} y1={y} x2={width} y2={y} stroke="#E8E4DA" strokeWidth="1" />
          ))}

          {/* Origin marker at x = 0m */}
          <line
            x1={width / 2}
            y1={groundY - 12}
            x2={width / 2}
            y2={groundY}
            stroke="#EA580C"
            strokeWidth="2"
            strokeDasharray="3 3"
          />

          {/* Ground floor & ruler ticks */}
          <rect x={0} y={groundY} width={width} height={height - groundY} fill="#EBE7DC" />
          <line x1={0} y1={groundY} x2={width} y2={groundY} stroke="#A8A29E" strokeWidth="2" />
          {[-2, -1, 0, 1, 2].map((m) => {
            const tx = width / 2 + m * pxPerM;
            return (
              <g key={`tick-${m}`}>
                <line x1={tx} y1={groundY} x2={tx} y2={groundY + 7} stroke="#78716C" strokeWidth="1.5" />
                <text
                  x={tx}
                  y={groundY + 20}
                  textAnchor="middle"
                  className="fill-stone-500 font-mono text-[9.5px]"
                >
                  {m === 0 ? "0m" : `${m > 0 ? "+" : ""}${m}m`}
                </text>
              </g>
            );
          })}

          {/* Plumb vertical balance reference */}
          <line
            x1={robotCx}
            y1={wheelCenterY - 122}
            x2={robotCx}
            y2={wheelCenterY}
            stroke="#D6D3CD"
            strokeWidth="1.5"
            strokeDasharray="4 4"
          />

          {/* Tilted Chassis & Pendulum Mast */}
          <g transform={`translate(${robotCx}, ${wheelCenterY}) rotate(${thetaDeg})`}>
            <rect x={-7} y={-106} width={14} height={106} rx={6} fill={accentHex} />
            <rect
              x={-22}
              y={-122}
              width={44}
              height={24}
              rx={7}
              fill="#FFFFFF"
              stroke={accentHex}
              strokeWidth="2.5"
            />
            <circle cx={0} cy={-110} r={4} fill={tipped ? "#DC2626" : "#EA580C"} />
            <line x1={-4} y1={-70} x2={4} y2={-70} stroke="#FFFFFF" strokeOpacity="0.6" strokeWidth="2" />
            <line x1={-4} y1={-56} x2={4} y2={-56} stroke="#FFFFFF" strokeOpacity="0.6" strokeWidth="2" />
          </g>

          {/* Two-Wheeled Drive Hub */}
          <g transform={`translate(${robotCx}, ${wheelCenterY}) rotate(${wheelSpinDeg})`}>
            <circle cx={0} cy={0} r={wheelRadius} fill="#292524" />
            <circle cx={0} cy={0} r={wheelRadius - 6} fill="#F5F5F4" stroke="#57534E" strokeWidth="1.5" />
            <line x1={-14} y1={0} x2={14} y2={0} stroke="#78716C" strokeWidth="2" />
            <line x1={0} y1={-14} x2={0} y2={14} stroke="#78716C" strokeWidth="2" />
            <circle cx={0} cy={0} r={4.5} fill={accentHex} />
          </g>

          {/* Push Impulse Arrow */}
          {pushPulseDir !== 0 && (
            <g transform={`translate(${robotCx + (pushPulseDir > 0 ? -56 : 56)}, ${wheelCenterY - 88})`}>
              <line
                x1={pushPulseDir > 0 ? -24 : 24}
                y1={0}
                x2={pushPulseDir > 0 ? 14 : -14}
                y2={0}
                stroke="#EA580C"
                strokeWidth="4"
                strokeLinecap="round"
              />
              <polygon points={pushPulseDir > 0 ? "18,0 6,-7 6,7" : "-18,0 -6,-7 -6,7"} fill="#EA580C" />
            </g>
          )}
        </svg>

        {onShove && !tipped && (
          <div className="pointer-events-auto absolute inset-0 grid grid-cols-2">
            <button
              type="button"
              aria-label="Click left side to push robot right"
              title="Click left side to push robot right"
              onClick={() => onShove(1)}
              className="h-full w-full cursor-pointer bg-transparent"
            />
            <button
              type="button"
              aria-label="Click right side to push robot left"
              title="Click right side to push robot left"
              onClick={() => onShove(-1)}
              className="h-full w-full cursor-pointer bg-transparent"
            />
          </div>
        )}

        {tipped && (
          <div className="absolute inset-0 flex items-center justify-center bg-white/80 backdrop-blur-[1px]">
            <div className="rounded-lg border border-rose-200 bg-white px-4 py-2 text-center shadow-sm">
              <div className="text-xs font-bold text-rose-700">Robot Tipped Over (&gt;45°)</div>
              <div className="text-[11px] text-stone-500">Hit Reset to stand it back up</div>
            </div>
          </div>
        )}
      </div>

      {/* Actuator utilization bar */}
      <div className="mt-2.5 flex items-center gap-2.5 text-xs">
        <span className="w-24 shrink-0 text-[11px] font-medium text-stone-500">Motor Load</span>
        <div className="h-2 flex-1 overflow-hidden rounded-full bg-[#EFECE6]">
          <div
            className="h-full rounded-full transition-all duration-75"
            style={{ width: `${Math.max(2, torquePct)}%`, backgroundColor: accentHex }}
          />
        </div>
        <span className="w-12 text-right font-mono text-[11px] text-stone-600">{torquePct.toFixed(0)}%</span>
      </div>
    </div>
  );
}
