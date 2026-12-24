import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import App from "./App";

describe("Upright Self-Balancing Lab", () => {
  it("renders side-by-side comparison, switches to gain tuning and 6s benchmark", () => {
    render(<App />);
    expect(screen.getByText("Upright")).toBeInTheDocument();
    expect(screen.getByText("Classic PID Controller")).toBeInTheDocument();
    expect(screen.getByText("Optimal LQR Controller")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Push Left/i }));

    fireEvent.click(screen.getByRole("button", { name: /Tune Gains/i }));
    expect(screen.getByText(/Tune Controller Behavior/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /6s Benchmark/i }));
    expect(screen.getByText(/6-Second Disturbance Benchmark/i)).toBeInTheDocument();
    expect(screen.getByText(/-95\.7%/)).toBeInTheDocument();
    expect(screen.getByText(/-48\.9%/)).toBeInTheDocument();
  });
});
