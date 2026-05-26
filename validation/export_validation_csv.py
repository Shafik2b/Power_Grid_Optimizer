"""
export_validation_csv.py

Generate visual validation CSVs with parsed values, recomputed checks, and pass/fail flags.

How to run (from project root):
  python validation/export_validation_csv.py
  python validation/export_validation_csv.py --ir-input generated/mock_ir_report.txt --em-input generated/mock_em_report.txt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from parse_em_report import parse_em_report  # noqa: E402
from parse_ir_report import parse_ir_report  # noqa: E402

VALIDATION_DIR = Path(__file__).resolve().parent
DEFAULT_IR_FIXTURE = VALIDATION_DIR / "fixtures" / "ir_single_line.txt"
DEFAULT_EM_FIXTURE = VALIDATION_DIR / "fixtures" / "em_single_line.txt"
DEFAULT_OUTDIR = VALIDATION_DIR / "output"


def _bool_to_pass_fail(value: bool) -> str:
    return "PASS" if value else "FAIL"


def build_ir_validation_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["v_actual_calc_v"] = out["v_nom_v"] - out["ir_drop_mv"] / 1000.0
    out["margin_calc_mv"] = (out["v_actual_v"] - out["vmin_spec_v"]) * 1000.0
    out["status_calc"] = out["margin_mv"].apply(lambda m: "PASS" if m >= 0.0 else "FAIL")

    out["v_actual_delta_v"] = out["v_actual_v"] - out["v_actual_calc_v"]
    out["margin_delta_mv"] = out["margin_mv"] - out["margin_calc_mv"]

    out["v_actual_ok"] = out["v_actual_delta_v"].abs() <= 1e-6
    out["margin_ok"] = out["margin_delta_mv"].abs() <= 0.01
    out["status_ok"] = out["status"] == out["status_calc"]
    out["overall_ok"] = out["v_actual_ok"] & out["margin_ok"] & out["status_ok"]
    out["overall_result"] = out["overall_ok"].map(_bool_to_pass_fail)

    column_order = [
        "tile_id",
        "x",
        "y",
        "layer",
        "v_nom_v",
        "ir_drop_mv",
        "v_actual_v",
        "v_actual_calc_v",
        "v_actual_delta_v",
        "vmin_spec_v",
        "margin_mv",
        "margin_calc_mv",
        "margin_delta_mv",
        "status",
        "status_calc",
        "v_actual_ok",
        "margin_ok",
        "status_ok",
        "overall_ok",
        "overall_result",
    ]
    return out[column_order]


def build_em_validation_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["j_calc_a_per_cm2"] = out["current_ma"] * 1e5 / (out["width_um"] * out["thickness_um"])
    out["margin_calc_pct"] = (out["j_limit_a_per_cm2"] - out["j_a_per_cm2"]) / out["j_limit_a_per_cm2"] * 100.0
    out["status_calc"] = out["margin_pct"].apply(lambda m: "PASS" if m >= 0.0 else "VIOL")

    out["j_delta_a_per_cm2"] = out["j_a_per_cm2"] - out["j_calc_a_per_cm2"]
    out["margin_delta_pct"] = out["margin_pct"] - out["margin_calc_pct"]

    out["j_ok"] = out["j_delta_a_per_cm2"].abs() <= 0.5
    out["margin_ok"] = out["margin_delta_pct"].abs() <= 0.01
    out["status_ok"] = out["status"] == out["status_calc"]
    out["overall_ok"] = out["j_ok"] & out["margin_ok"] & out["status_ok"]
    out["overall_result"] = out["overall_ok"].map(_bool_to_pass_fail)

    column_order = [
        "tile_id",
        "wire_id",
        "x",
        "y",
        "layer",
        "current_ma",
        "width_um",
        "thickness_um",
        "j_a_per_cm2",
        "j_calc_a_per_cm2",
        "j_delta_a_per_cm2",
        "j_limit_a_per_cm2",
        "margin_pct",
        "margin_calc_pct",
        "margin_delta_pct",
        "status",
        "status_calc",
        "j_ok",
        "margin_ok",
        "status_ok",
        "overall_ok",
        "overall_result",
    ]
    return out[column_order]


def build_summary_rows(
    report_type: str,
    input_path: Path,
    validation_df: pd.DataFrame,
    parse_warnings: list[str],
) -> list[dict[str, object]]:
    fail_count = int((~validation_df["overall_ok"]).sum())
    return [
        {
            "report_type": report_type,
            "input_path": str(input_path),
            "row_count": len(validation_df),
            "pass_count": int(validation_df["overall_ok"].sum()),
            "fail_count": fail_count,
            "validation_result": "PASS" if fail_count == 0 else "FAIL",
            "parse_warning_count": len(parse_warnings),
            "notes": "; ".join(parse_warnings) if parse_warnings else "",
        }
    ]


def export_validation_csv(
    ir_input: Path,
    em_input: Path,
    outdir: Path,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)

    ir_df, ir_report = parse_ir_report(ir_input)
    em_df, em_report = parse_em_report(em_input)

    ir_validation = build_ir_validation_df(ir_df)
    em_validation = build_em_validation_df(em_df)

    ir_csv = outdir / "ir_validation.csv"
    em_csv = outdir / "em_validation.csv"
    summary_csv = outdir / "validation_summary.csv"

    ir_validation.to_csv(ir_csv, index=False)
    em_validation.to_csv(em_csv, index=False)

    summary_rows = build_summary_rows("IR", ir_input, ir_validation, ir_report.warnings)
    summary_rows.extend(build_summary_rows("EM", em_input, em_validation, em_report.warnings))
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)

    print(f"Wrote {ir_csv}")
    print(f"Wrote {em_csv}")
    print(f"Wrote {summary_csv}")
    print()
    print("Open the CSV files and check:")
    print("  - parsed vs *_calc columns should match (deltas near 0)")
    print("  - *_ok columns should be True")
    print("  - overall_result should be PASS for every row")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export visual validation CSVs for IR and EM parsing.")
    parser.add_argument(
        "--ir-input",
        type=str,
        default=str(DEFAULT_IR_FIXTURE),
        help="IR report path (default: single-line fixture).",
    )
    parser.add_argument(
        "--em-input",
        type=str,
        default=str(DEFAULT_EM_FIXTURE),
        help="EM report path (default: single-line fixture).",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default=str(DEFAULT_OUTDIR),
        help="Output directory for validation CSV files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    export_validation_csv(
        ir_input=Path(args.ir_input),
        em_input=Path(args.em_input),
        outdir=Path(args.outdir),
    )


if __name__ == "__main__":
    main()
