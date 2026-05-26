"""
validate_parse_em.py

Very simple parse validation: load a one-line EM fixture and check parsed values.

How to run (from project root):
  python validation/validate_parse_em.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from parse_em_report import parse_em_report  # noqa: E402

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "em_single_line.txt"

EXPECTED = {
    "tile_id": "TILE_X4_Y3_LM1",
    "wire_id": "WIRE_M1_X4_Y3",
    "x": 4,
    "y": 3,
    "layer": "M1",
    "current_ma": 1.2,
    "width_um": 0.8,
    "thickness_um": 0.08,
    "j_a_per_cm2": 1_875_000.0,
    "j_limit_a_per_cm2": 2_500_000.0,
    "margin_pct": 25.0,
    "status": "PASS",
}


def run_validation() -> None:
    df, report = parse_em_report(FIXTURE_PATH, strict=True)

    if report.row_count != 1:
        raise AssertionError(f"Expected 1 row, got {report.row_count}")
    if len(df) != 1:
        raise AssertionError(f"Expected DataFrame length 1, got {len(df)}")

    row = df.iloc[0]
    failures: list[str] = []

    for field, expected in EXPECTED.items():
        actual = row[field]
        if isinstance(expected, float):
            if abs(float(actual) - expected) > 0.5:
                failures.append(f"{field}: expected {expected}, got {actual}")
        else:
            if actual != expected:
                failures.append(f"{field}: expected {expected!r}, got {actual!r}")

    if report.synthetic is not True:
        failures.append(f"synthetic: expected True, got {report.synthetic}")
    if report.data_kind != "EM_GRID_SYNTHETIC":
        failures.append(f"data_kind: expected EM_GRID_SYNTHETIC, got {report.data_kind}")
    if report.seed != 999:
        failures.append(f"seed: expected 999, got {report.seed}")

    if failures:
        print("VALIDATION FAILED")
        for item in failures:
            print(f"  - {item}")
        raise SystemExit(1)

    print("VALIDATION PASSED")
    print(f"  fixture: {FIXTURE_PATH}")
    print(f"  parsed tile: {row['tile_id']} at (x={row['x']}, y={row['y']})")
    print(
        f"  j={row['j_a_per_cm2']:.3f} A/cm^2, margin_pct={row['margin_pct']:.3f} %, status={row['status']}"
    )


if __name__ == "__main__":
    run_validation()
