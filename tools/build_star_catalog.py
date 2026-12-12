#!/usr/bin/env python3
"""
Builds Space-Explorer's compact binary real-star catalog (`assets/data/real_stars.bin`)
from the public HYG Stellar Database (Hipparcos + Yale Bright Star Catalog + Gliese).

Output binary format (little-endian):
  Header (16 bytes):
    magic:    4 bytes  b"SPST"
    version:  u32      1
    count:    u32      number of star records
    reserved: u32      0

  Per-star record (20 bytes):
    pos_x_ly: f32      3D J2000 Heliocentric Ecliptic X in light-years (+X = Vernal Equinox)
    pos_y_ly: f32      3D J2000 Heliocentric Ecliptic Y in light-years (+Y = North Ecliptic Pole)
    pos_z_ly: f32      3D J2000 Heliocentric Ecliptic Z in light-years (-Z = Ecliptic lon +90 deg)
    abs_mag:  f32      Absolute visual magnitude M_V consistent with `dist_ly` & apparent V
    temp_k:   f32      Effective blackbody temperature (K) via Ballesteros (B-V) formula

Matches `crate::ephemeris::icrs_j2000_to_bevy_position` identically (obliquity = 23.4392911 deg).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import math
import os
import struct
import sys
from pathlib import Path

J2000_OBLIQUITY_RAD = math.radians(23.4392911)
PC_TO_LY = 3.261563777167433


def icrs_to_bevy_ecliptic_unit(ra_deg: float, dec_deg: float) -> tuple[float, float, float]:
    """Exact mirror of `src/ephemeris.rs::icrs_j2000_to_bevy_position` for unit distance."""
    alpha = math.radians(ra_deg)
    delta = math.radians(dec_deg)

    x_eq = math.cos(delta) * math.cos(alpha)
    y_eq = math.cos(delta) * math.sin(alpha)
    z_eq = math.sin(delta)

    cos_e = math.cos(J2000_OBLIQUITY_RAD)
    sin_e = math.sin(J2000_OBLIQUITY_RAD)
    x_ecl = x_eq
    y_ecl = y_eq * cos_e + z_eq * sin_e
    z_ecl = -y_eq * sin_e + z_eq * cos_e

    return (x_ecl, z_ecl, -y_ecl)


def bv_to_temp_k(ci_str: str, spect: str) -> float:
    """Ballesteros (2012) B-V color-index -> blackbody effective temperature (K), with spectral fallback."""
    try:
        ci = float(ci_str)
        if math.isfinite(ci):
            ci_clamped = max(-0.40, min(2.20, ci))
            t = 4600.0 * (1.0 / (0.92 * ci_clamped + 1.7) + 1.0 / (0.92 * ci_clamped + 0.62))
            return max(2400.0, min(32000.0, t))
    except (TypeError, ValueError):
        pass

    s = (spect or "").strip().upper()
    if s.startswith("O"):
        return 30000.0
    if s.startswith("B"):
        return 16000.0
    if s.startswith("A"):
        return 9000.0
    if s.startswith("F"):
        return 6800.0
    if s.startswith("G"):
        return 5700.0
    if s.startswith("K"):
        return 4400.0
    if s.startswith("M"):
        return 3200.0
    return 5800.0


def fallback_distance_pc(mag: float, spect: str) -> float:
    """Estimates a realistic distance (pc) when Hipparcos parallax is missing/sentinel (`dist >= 99999 pc`)."""
    s = (spect or "").strip().upper()
    # Rough luminosity class / spectral type absolute magnitude M_V
    if "IA" in s or "IB" in s:
        mv = -5.5
    elif "II" in s and "III" not in s:
        mv = -2.2
    elif "III" in s:
        mv = 0.4
    elif s.startswith("O"):
        mv = -4.5
    elif s.startswith("B"):
        mv = -1.5
    elif s.startswith("A"):
        mv = 1.0
    elif s.startswith("F"):
        mv = 3.0
    elif s.startswith("G"):
        mv = 4.5
    elif s.startswith("K"):
        mv = 5.5
    else:
        mv = 0.5
    dist_pc = 10.0 ** ((mag - mv + 5.0) / 5.0)
    return max(80.0, min(4000.0, dist_pc))


def open_csv(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace", newline="")
    return open(path, "r", encoding="utf-8", errors="replace", newline="")


def build_catalog(input_path: Path, output_path: Path, max_mag: float, nearby_ly: float) -> None:
    nearby_pc = nearby_ly / PC_TO_LY
    records: list[tuple[float, float, float, float, float, float, str]] = []

    with open_csv(input_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                mag = float(row.get("mag", "99"))
                ra_h = float(row.get("ra", ""))
                dec_deg = float(row.get("dec", ""))
                dist_pc = float(row.get("dist", "100000"))
            except (TypeError, ValueError):
                continue

            if not (math.isfinite(mag) and math.isfinite(ra_h) and math.isfinite(dec_deg)):
                continue

            # Exclude Sol (id 0 or dist < 0.01 pc)
            if dist_pc < 0.01:
                continue

            is_naked_eye = mag <= max_mag
            is_nearby = dist_pc <= nearby_pc and mag <= 16.0
            if not (is_naked_eye or is_nearby):
                continue

            # HYG uses 100000.0 pc as sentinel for missing/negative parallax
            if not math.isfinite(dist_pc) or dist_pc >= 99999.0:
                dist_pc = fallback_distance_pc(mag, row.get("spect", ""))

            dist_ly = dist_pc * PC_TO_LY
            ux, uy, uz = icrs_to_bevy_ecliptic_unit(ra_h * 15.0, dec_deg)
            px, py, pz = ux * dist_ly, uy * dist_ly, uz * dist_ly

            # Compute self-consistent M_V so reconstructing V at origin (Sol) recovers exact apparent mag!
            abs_mag = mag - 5.0 * math.log10(max(dist_pc, 0.01) / 10.0)
            temp_k = bv_to_temp_k(row.get("ci", ""), row.get("spect", ""))
            proper = (row.get("proper") or "").strip()

            records.append((px, py, pz, abs_mag, temp_k, mag, proper))

    # Sort brightest apparent magnitude first (Sirius = index 0!) for deterministic ordering
    records.sort(key=lambda r: r[5])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as out:
        out.write(struct.pack("<4sIII", b"SPST", 1, len(records), 0))
        for px, py, pz, abs_mag, temp_k, _mag, _proper in records:
            out.write(struct.pack("<fffff", px, py, pz, abs_mag, temp_k))

    size_kb = output_path.stat().st_size / 1024.0
    print(f"[build_star_catalog] Wrote {len(records)} real stars -> {output_path} ({size_kb:.1f} KiB)")

    # Print verification summary for iconic naked-eye & nearby stars
    landmarks = {
        "Sirius", "Canopus", "Rigil Kentaurus", "Arcturus", "Vega", "Capella",
        "Rigel", "Procyon", "Betelgeuse", "Altair", "Aldebaran", "Spica",
        "Antares", "Deneb", "Polaris", "Proxima Centauri", "Barnard's Star",
    }
    print("\nLandmark Star Verification:")
    for px, py, pz, abs_mag, temp_k, mag, proper in records:
        if proper in landmarks:
            d_ly = math.sqrt(px * px + py * py + pz * pz)
            print(
                f"  {proper:18s} | V={mag:+5.2f} | M_V={abs_mag:+5.2f} | "
                f"d={d_ly:7.2f} ly | T={temp_k:6.0f} K | pos=({px:+7.1f}, {py:+7.1f}, {pz:+7.1f})"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Space-Explorer binary real star catalog")
    parser.add_argument("--input", type=Path, required=True, help="Path to HYG .csv or .csv.gz file")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assets/data/real_stars.bin"),
        help="Output binary catalog path (default: assets/data/real_stars.bin)",
    )
    parser.add_argument("--max-mag", type=float, default=6.5, help="Max visual magnitude (default: 6.5)")
    parser.add_argument("--nearby-ly", type=float, default=30.0, help="Include all faint stars within N ly")
    args = parser.parse_args()

    if not args.input.exists():
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        return 1

    build_catalog(args.input, args.output, args.max_mag, args.nearby_ly)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
