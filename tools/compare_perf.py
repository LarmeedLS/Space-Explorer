#!/usr/bin/env python3
"""Compare two Space-Explorer performance logs (/tmp/space-perf.txt.bak vs /tmp/space-perf.txt).

Usage:
    python3 tools/compare_perf.py
    python3 tools/compare_perf.py /tmp/space-perf.txt.bak /tmp/space-perf.txt
    python3 tools/compare_perf.py --min-fps 100 --include-vsync
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass

LINE_RE = re.compile(
    r"t=\s*(\d+)s \| "
    r"FPS cur=\s*([\d.]+) avg=\s*([\d.]+) min=\s*([\d.]+) max=\s*([\d.]+) 1%low=\s*([\d.]+) \| "
    r"ms avg=\s*([\d.]+) p99=\s*([\d.]+) \| "
    r"CPU\s*([\d.]+)% .* \| RAM\s*(\d+) MiB \| GPU\s*(\d+)% \| "
    r"VRAM Game\s*(\d+) MiB .* \| "
    r"VSync=(\S+) (\S+) (\S+) (.+?) β=([\d.]+) γ=([\d.]+)"
)


@dataclass
class Sample:
    t: int
    fps: float
    low1: float
    p99_ms: float
    cpu_pct: float
    ram_mib: int
    gpu_pct: int
    vram_mib: int
    vsync: str
    view: str
    hud: str
    scene: str
    beta: float
    gamma: float


@dataclass
class Summary:
    n: int
    fps: float
    low1: float
    peak: float
    avg_ms: float
    p99_ms: float
    cpu_pct: float
    core_ms: float
    gpu_pct: float


def parse_log(path: str) -> list[Sample]:
    samples: list[Sample] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = LINE_RE.search(line)
            if not m:
                continue
            samples.append(
                Sample(
                    t=int(m.group(1)),
                    fps=float(m.group(2)),
                    low1=float(m.group(6)),
                    p99_ms=float(m.group(8)),
                    cpu_pct=float(m.group(9)),
                    ram_mib=int(m.group(10)),
                    gpu_pct=int(m.group(11)),
                    vram_mib=int(m.group(12)),
                    vsync=m.group(13),
                    view=m.group(14),
                    hud=m.group(15),
                    scene=m.group(16),
                    beta=float(m.group(17)),
                    gamma=float(m.group(18)),
                )
            )
    return samples


def summarize(rows: list[Sample]) -> Summary | None:
    if not rows:
        return None
    n = len(rows)
    fps = sum(r.fps for r in rows) / n
    avg_ms = sum(1000.0 / max(r.fps, 1e-3) for r in rows) / n
    low1 = sum(r.low1 for r in rows) / n
    peak = max(r.fps for r in rows)
    p99_ms = sum(r.p99_ms for r in rows) / n
    cpu_pct = sum(r.cpu_pct for r in rows) / n
    core_ms = (cpu_pct / 100.0) * avg_ms
    gpu_pct = sum(r.gpu_pct for r in rows) / n
    return Summary(
        n=n,
        fps=fps,
        low1=low1,
        peak=peak,
        avg_ms=avg_ms,
        p99_ms=p99_ms,
        cpu_pct=cpu_pct,
        core_ms=core_ms,
        gpu_pct=gpu_pct,
    )


def colorize(text: str, delta: float, higher_is_better: bool, use_color: bool, deadband: float = 0.5) -> str:
    if not use_color or abs(delta) < deadband:
        return text
    good = delta > 0 if higher_is_better else delta < 0
    code = "\033[32m" if good else "\033[31m"
    return f"{code}{text}\033[0m"


def fmt_delta(delta: float, suffix: str = "", higher_is_better: bool = True, use_color: bool = False, deadband: float = 0.5) -> str:
    raw = f"{delta:+.1f}{suffix}"
    return colorize(f"{raw:>8s}", delta, higher_is_better, use_color, deadband)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two Space-Explorer performance logs.")
    parser.add_argument("old_log", nargs="?", default="/tmp/space-perf.txt.bak", help="Baseline log (default: /tmp/space-perf.txt.bak)")
    parser.add_argument("new_log", nargs="?", default="/tmp/space-perf.txt", help="New log (default: /tmp/space-perf.txt)")
    parser.add_argument("--min-fps", type=float, default=65.0, help="Ignore alt-tab/quit dips below this FPS (default: 65)")
    parser.add_argument("--include-vsync", action="store_true", help="Include VSync=ON samples (default: VSync=OFF only if present)")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    args = parser.parse_args()

    for p in (args.old_log, args.new_log):
        if not os.path.exists(p):
            print(f"Error: file not found: {p}", file=sys.stderr)
            return 1

    old_raw = parse_log(args.old_log)
    new_raw = parse_log(args.new_log)
    if not old_raw or not new_raw:
        print("Error: one or both logs contain no 1-second history rows.", file=sys.stderr)
        return 1

    use_color = sys.stdout.isatty() and not args.no_color

    def filter_active(rows: list[Sample]) -> tuple[list[Sample], int]:
        has_vsync_off = any(r.vsync == "OFF" for r in rows)
        kept = [
            r
            for r in rows
            if r.fps >= args.min_fps
            and (args.include_vsync or not has_vsync_off or r.vsync == "OFF")
        ]
        return kept, len(rows) - len(kept)

    old_act, old_drop = filter_active(old_raw)
    new_act, new_drop = filter_active(new_raw)

    print(f"Old: {args.old_log} ({len(old_act)}s active, {old_drop}s skipped)")
    print(f"New: {args.new_log} ({len(new_act)}s active, {new_drop}s skipped)")
    print()

    phases: list[tuple[str, callable]] = [
        ("All Active", lambda rs: rs),
        ("Cockpit Active", lambda rs: [r for r in rs if r.view == "Cockpit"]),
        ("Initial Terra Orbit", lambda rs: [r for r in rs if r.t <= 25 and r.beta < 0.01]),
        ("Sol Hover", lambda rs: [r for r in rs if r.scene.startswith("Sol ") and r.beta < 0.01]),
        ("Relativistic (β>=0.05)", lambda rs: [r for r in rs if r.beta >= 0.05]),
        ("High-γ (γ>=1.5)", lambda rs: [r for r in rs if r.gamma >= 1.5]),
        (
            "Post-Lorentz Terra",
            lambda rs: [
                r
                for r in rs
                if r.t > 60
                and (r.scene.startswith("Terra ") or r.scene.startswith("Station Alpha"))
                and r.beta < 0.01
            ],
        ),
        ("Minimal HUD", lambda rs: [r for r in rs if r.hud == "Minimal"]),
        ("Full HUD", lambda rs: [r for r in rs if r.hud == "Full"]),
        ("Gaia BH1 Close", lambda rs: [r for r in rs if "Gaia" in r.scene and r.gamma < 1.1]),
        ("RX J1856 Close", lambda rs: [r for r in rs if "RX J1856" in r.scene and r.gamma < 1.1]),
    ]

    header = (
        f"{'Phase':<23s} | {'Old FPS (1%low)':>16s} | {'New FPS (1%low)':>16s} | "
        f"{'Δ FPS':>8s} | {'Δ 1%low':>8s} | {'p99 ms':>13s} | {'CPU%':>11s} | {'GPU%':>9s}"
    )
    sep = "-" * len(header)
    print(header)
    print(sep)

    for name, pred in phases:
        s_old = summarize(pred(old_act))
        s_new = summarize(pred(new_act))
        if s_old is None and s_new is None:
            continue
        # Only print HUD / compact-object rows if both runs have them (or if it's a main phase)
        if name in ("Minimal HUD", "Full HUD", "Gaia BH1 Close", "RX J1856 Close"):
            if s_old is None or s_new is None:
                continue
        if name == "Cockpit Active" and s_old and s_new and s_old.n == len(old_act) and s_new.n == len(new_act):
            continue

        old_str = f"{s_old.fps:5.1f} ({s_old.low1:5.1f})" if s_old else f"{'—':>16s}"
        new_str = f"{s_new.fps:5.1f} ({s_new.low1:5.1f})" if s_new else f"{'—':>16s}"
        if s_old and s_new:
            d_fps = fmt_delta(s_new.fps - s_old.fps, "", True, use_color)
            d_low = fmt_delta(s_new.low1 - s_old.low1, "", True, use_color)
            p99_str = f"{s_old.p99_ms:4.2f} -> {s_new.p99_ms:4.2f}"
            cpu_str = f"{s_old.cpu_pct:4.0f} -> {s_new.cpu_pct:4.0f}"
            gpu_str = f"{s_old.gpu_pct:3.0f} -> {s_new.gpu_pct:3.0f}"
        else:
            d_fps = f"{'—':>8s}"
            d_low = f"{'—':>8s}"
            p99_str = f"{'—':>13s}"
            cpu_str = f"{'—':>11s}"
            gpu_str = f"{'—':>9s}"

        print(f"{name:<23s} | {old_str:>16s} | {new_str:>16s} | {d_fps} | {d_low} | {p99_str:>13s} | {cpu_str:>11s} | {gpu_str:>9s}")

    s_old_all = summarize(old_act)
    s_new_all = summarize(new_act)
    if s_old_all and s_new_all:
        print(sep)
        pct_fps = 100.0 * (s_new_all.fps - s_old_all.fps) / max(s_old_all.fps, 1e-3)
        pct_cpu = 100.0 * (s_new_all.core_ms - s_old_all.core_ms) / max(s_old_all.core_ms, 1e-3)
        print(
            f"Summary: Avg FPS {s_old_all.fps:.1f} -> {s_new_all.fps:.1f} ({pct_fps:+.1f}%) | "
            f"Peak {s_old_all.peak:.1f} -> {s_new_all.peak:.1f} | "
            f"CPU work/frame {s_old_all.core_ms:.2f} -> {s_new_all.core_ms:.2f} core-ms ({pct_cpu:+.1f}%)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
