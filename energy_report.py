"""
Convert 1 Hz hardware telemetry (telemetry_log.csv) into modeled CPU package
energy (Joules, Wh, kWh) and location-dependent CO2e emissions.

Model:
    P(t) = P_idle + (P_max - P_idle) * (cpu_util_pct / 100.0)
    E    = sum(P(t) * dt)
    CO2e = E[kWh] * grid_intensity[gCO2e/kWh]

Usage:
    python energy_report.py telemetry_log.csv
    python energy_report.py telemetry_log.csv --p-idle 2.5 --p-max 17 --frames 658
"""

import argparse
import math
import csv
from datetime import datetime
from pathlib import Path

# Assumed CPU package power scenarios (Watts): (P_idle, P_max)
SCENARIOS = {
    "low": (1.5, 10.0),
    "central": (2.0, 15.0),
    "high": (3.0, 25.0),
}

# Grid carbon intensities (gCO2e/kWh) with scope and source
GRID_INTENSITIES = {
    "Egypt (Ember 2025, lifecycle generation)": 559.0,
    "World (Ember 2025, lifecycle generation)": 458.0,
    "EU avg (Ember 2025, lifecycle generation)": 210.0,
    "France (ADEME Base Carbone, consumption mix)": 52.0,
    "France (Ember 2025, lifecycle generation)": 41.0,
    "France (RTE 2025, direct generation only)": 17.3,
}

TIME_CANDIDATES = (
    "elapsed_s", "elapsed", "t", "time_s", "seconds", "timestamp", "time", "ts"
)
CPU_CANDIDATES = (
    "cpu_percent_system",
    "sys_cpu_pct", "system_cpu_pct", "cpu_pct", "cpu_percent",
    "cpu_util", "cpu_utilisation", "cpu_utilization", "cpu"
)
FRAME_CANDIDATES = ("frames_processed", "frames", "frame", "frame_idx", "frame_count")


def pick_column(headers: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {h.strip().lower(): h for h in headers}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def parse_time(val: str) -> float:
    val = val.strip()
    try:
        return float(val)
    except ValueError:
        return datetime.fromisoformat(val.replace("Z", "+00:00")).timestamp()


def load_telemetry(csv_path: Path, time_col: str | None, cpu_col: str | None):
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        headers = reader.fieldnames or []
        t_col = time_col or pick_column(headers, TIME_CANDIDATES)
        c_col = cpu_col or pick_column(headers, CPU_CANDIDATES)
        f_col = pick_column(headers, FRAME_CANDIDATES)

        if not c_col:
            raise SystemExit(
                f"Could not find a CPU column in {headers}. Pass --cpu-col explicitly."
            )

        times, cpus, last_frame = [], [], None
        for idx, row in enumerate(reader):
            raw_cpu = (row.get(c_col) or "").strip()
            if not raw_cpu:
                continue
            cpu_val = float(raw_cpu)
            cpus.append(cpu_val)
            times.append(parse_time(row[t_col]) if t_col and row.get(t_col) else float(idx+1))
            if f_col and (row.get(f_col) or "").strip():
                try:
                    last_frame = int(float(row[f_col]))
                except ValueError:
                    pass

    if not cpus:
        raise SystemExit(f"No valid telemetry rows found in {csv_path}.")

    if t_col and t_col.lower() in ("timestamp","time","ts"):
        # No recorded origin for absolute clocks. Integrate only observed intervals.
        times = [t-times[0] for t in times]
    scale = 100.0 if max(cpus)>1 or "percent" in c_col.lower() or "pct" in c_col.lower() else 1.0
    utils = [c/scale for c in cpus]
    if any(not 0 <= u <= 1 for u in utils):
        raise ValueError("Expected system utilization between 0 and 100 percent")
    return times, utils, last_frame, (t_col or "row_index(1Hz)"), c_col


def integrate_energy_joules(times: list[float], utils: list[float], p_idle: float, p_max: float) -> float:
    if not times or len(times) != len(utils):
        raise ValueError("Expected matching nonempty time and utilization arrays")
    energy = previous = 0.0
    for t, u in zip(times, utils):
        if not math.isfinite(t) or t < previous:
            raise ValueError("Expected monotonic elapsed seconds")
        # psutil reports utilization since the preceding call, including the final partial interval.
        energy += (p_idle + (p_max - p_idle)*u) * (t-previous)
        previous = t
    return energy


def main():
    parser = argparse.ArgumentParser(description="Model CPU energy and CO2e from telemetry CSV.")
    parser.add_argument("csv_path", type=Path, help="Path to telemetry_log.csv")
    parser.add_argument("--p-idle", type=float, default=None, help="Custom idle package power (W)")
    parser.add_argument("--p-max", type=float, default=None, help="Custom full-load package power (W)")
    parser.add_argument("--frames", type=int, default=None, help="Total frames processed (for J/frame)")
    parser.add_argument("--time-col", type=str, default=None, help="Override timestamp column name")
    parser.add_argument("--cpu-col", type=str, default=None, help="Override CPU utilization column name")
    args = parser.parse_args()

    times, utils, inferred_frames, t_col, c_col = load_telemetry(
        args.csv_path, args.time_col, args.cpu_col
    )
    duration_s = times[-1]
    if duration_s <= 0:
        parser.error("Need a positive observed duration")
    mean_cpu_pct = 100 * integrate_energy_joules(times, utils, 0, 1) / duration_s
    frames = args.frames or inferred_frames

    print(f"File: {args.csv_path.name} | Samples: {len(utils)} | Duration: {duration_s:.1f} s")
    print(f"Columns: time='{t_col}', cpu='{c_col}' | Mean CPU util: {mean_cpu_pct:.1f}%")
    if frames:
        print(f"Frames: {frames}")
    print("-" * 74)

    if args.p_idle is not None and args.p_max is not None:
        scenarios = {"custom": (args.p_idle, args.p_max)}
    else:
        scenarios = SCENARIOS

    central_kwh = None
    for name, (p_idle, p_max) in scenarios.items():
        e_j = integrate_energy_joules(times, utils, p_idle, p_max)
        e_wh = e_j / 3600.0
        e_kwh = e_wh / 1000.0
        if name in ("central", "custom"):
            central_kwh = e_kwh
        per_frame = f" | {e_j / frames:.3f} J/frame" if frames else ""
        print(
            f"{name:8s} ({p_idle:4.1f}/{p_max:4.1f} W): "
            f"{e_j:8.1f} J ({e_wh:6.4f} Wh){per_frame}"
        )

    print("-" * 74)
    print("Modeled CO2e for central/custom scenario (mg CO2e):")
    for label, intensity in GRID_INTENSITIES.items():
        co2_mg = central_kwh * intensity * 1000.0
        print(f"  {label:48s}: {co2_mg:8.3f} mg  ({intensity:.1f} g/kWh)")

    eg = GRID_INTENSITIES["Egypt (Ember 2025, lifecycle generation)"]
    fr_lc = GRID_INTENSITIES["France (Ember 2025, lifecycle generation)"]
    print(f"Egypt vs France ratio: {eg / fr_lc:.1f}x (Ember lifecycle assumptions)")


if __name__ == "__main__":
    main()