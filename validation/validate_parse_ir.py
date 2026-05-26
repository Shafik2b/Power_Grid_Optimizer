"""
validate_parse_ir.py

Very simple parse validation: load a one-line IR fixture and check parsed values.

How to run (from project root):
  python validation/validate_parse_ir.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from parse_ir_report import parse_ir_report  # noqa: E402

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures" / "ir_single_line.txt"

EXPECTED = {
    "tile_id": "TILE_X3_Y2_LM1",
    "cell_id": "CELL_M1_X3_Y2",
    "x": 3,
    "y": 2,
    "layer": "M1",
    "v_nom_v": 1.0,
    "ir_drop_mv": 50.0,
    "v_actual_v": 0.95,
    "vmin_spec_v": 0.9,
    "margin_mv": 50.0,
    "status": "PASS",
}


def run_validation() -> None:
    df, report = parse_ir_report(FIXTURE_PATH, strict=True)

    if report.row_count != 1:
        raise AssertionError(f"Expected 1 row, got {report.row_count}")
    if len(df) != 1:
        raise AssertionError(f"Expected DataFrame length 1, got {len(df)}")

    row = df.iloc[0]
    failures: list[str] = []

    for field, expected in EXPECTED.items():
        actual = row[field]
        if isinstance(expected, float):
            if abs(float(actual) - expected) > 1e-9:
                failures.append(f"{field}: expected {expected}, got {actual}")
        else:
            if actual != expected:
                failures.append(f"{field}: expected {expected!r}, got {actual!r}")

    if report.synthetic is not True:
        failures.append(f"synthetic: expected True, got {report.synthetic}")
    if report.data_kind != "IR_DROP_GRID_SYNTHETIC":
        failures.append(f"data_kind: expected IR_DROP_GRID_SYNTHETIC, got {report.data_kind}")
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
    print(f"  v_actual_v={row['v_actual_v']:.6f} V, margin_mv={row['margin_mv']:.3f} mV, status={row['status']}")


if __name__ == "__main__":
    run_validation()
