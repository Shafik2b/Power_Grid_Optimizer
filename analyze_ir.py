"""
analyze_ir.py

Compute IR-drop KPIs and worst hotspots from a parsed IR grid DataFrame.

How to run:
  python analyze_ir.py --input generated/mock_ir_report.txt --outdir out/ir_analyze
  python analyze_ir.py --input out/ir_parse/parsed_ir.csv --outdir out/ir_analyze
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from parse_ir_report import VALID_STATUSES, load_ir_input


@dataclass
class IrKpis:
    tile_count: int
    pass_count: int
    fail_count: int
    unknown_count: int
    v_nom_v: float
    vmin_spec_v: float
    v_actual_min_v: float
    v_actual_max_v: float
    ir_drop_max_mv: float
    ir_drop_mean_mv: float
    margin_min_mv: float
    margin_mean_mv: float


@dataclass
class IrHotspot:
    tile_id: str
    x: int
    y: int
    layer: str
    v_actual_v: float
    ir_drop_mv: float
    margin_mv: float
    status: str


@dataclass
class IrAnalysisResult:
    kpis: IrKpis
    worst_by_margin: list[IrHotspot]
    worst_by_ir_drop: list[IrHotspot]
    grid_shape: tuple[int, int]
    assumptions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _row_to_hotspot(row: pd.Series) -> IrHotspot:
    return IrHotspot(
        tile_id=str(row["tile_id"]),
        x=int(row["x"]),
        y=int(row["y"]),
        layer=str(row["layer"]),
        v_actual_v=float(row["v_actual_v"]),
        ir_drop_mv=float(row["ir_drop_mv"]),
        margin_mv=float(row["margin_mv"]),
        status=str(row["status"]),
    )


def compute_ir_kpis(df: pd.DataFrame) -> IrKpis:
    if len(df) == 0:
        raise ValueError("Cannot compute IR KPIs from an empty grid.")

    status_counts = df["status"].value_counts()
    pass_count = int(status_counts.get("PASS", 0))
    fail_count = int(status_counts.get("FAIL", 0))
    unknown_count = int(len(df) - pass_count - fail_count)

    return IrKpis(
        tile_count=len(df),
        pass_count=pass_count,
        fail_count=fail_count,
        unknown_count=unknown_count,
        v_nom_v=float(df["v_nom_v"].iloc[0]),
        vmin_spec_v=float(df["vmin_spec_v"].iloc[0]),
        v_actual_min_v=float(df["v_actual_v"].min()),
        v_actual_max_v=float(df["v_actual_v"].max()),
        ir_drop_max_mv=float(df["ir_drop_mv"].max()),
        ir_drop_mean_mv=float(df["ir_drop_mv"].mean()),
        margin_min_mv=float(df["margin_mv"].min()),
        margin_mean_mv=float(df["margin_mv"].mean()),
    )


def select_worst_hotspots(df: pd.DataFrame, top_n: int = 10) -> tuple[list[IrHotspot], list[IrHotspot]]:
    if len(df) == 0:
        return [], []

    count = min(top_n, len(df))
    by_margin = [_row_to_hotspot(row) for _, row in df.nsmallest(count, "margin_mv").iterrows()]
    by_ir_drop = [_row_to_hotspot(row) for _, row in df.nlargest(count, "ir_drop_mv").iterrows()]
    return by_margin, by_ir_drop


def infer_grid_shape(df: pd.DataFrame) -> tuple[int, int]:
    if len(df) == 0:
        raise ValueError("Cannot infer grid shape from an empty grid.")

    if df[["x", "y"]].drop_duplicates().shape[0] != len(df):
        raise ValueError("Duplicate (x, y) coordinates detected in IR grid.")

    x_min = int(df["x"].min())
    y_min = int(df["y"].min())
    nx = int(df["x"].max()) + 1 - x_min
    ny = int(df["y"].max()) + 1 - y_min
    expected = nx * ny

    if x_min != 0 or y_min != 0:
        raise ValueError(
            f"Grid coordinates must start at (0, 0); found minimum (x={x_min}, y={y_min})."
        )
    if len(df) != expected:
        raise ValueError(f"Incomplete grid: expected {expected} tiles, found {len(df)}.")

    return nx, ny


def analyze_ir(df: pd.DataFrame, top_n: int = 10) -> IrAnalysisResult:
    if len(df) == 0:
        raise ValueError("Cannot analyze an empty IR grid.")

    warnings: list[str] = []
    unknown_statuses = sorted(set(df["status"]) - VALID_STATUSES)
    if unknown_statuses:
        warnings.append(f"Non-standard status values excluded from PASS/FAIL counts: {unknown_statuses}")

    kpis = compute_ir_kpis(df)
    worst_by_margin, worst_by_ir_drop = select_worst_hotspots(df, top_n=top_n)
    grid_shape = infer_grid_shape(df)
    assumptions = [
        "Worst-case metrics are computed over extracted grid tiles only.",
        "No dynamic or vectorless simulation context is modeled.",
        "Margin sign convention: margin_mv = (v_actual_v - vmin_spec_v) * 1000.",
    ]
    return IrAnalysisResult(
        kpis=kpis,
        worst_by_margin=worst_by_margin,
        worst_by_ir_drop=worst_by_ir_drop,
        grid_shape=grid_shape,
        assumptions=assumptions,
        warnings=warnings,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze parsed IR drop grid report.")
    parser.add_argument(
        "--input",
        required=True,
        type=str,
        help="Path to mock_ir_report.txt or parsed_ir.csv",
    )
    parser.add_argument("--outdir", required=True, type=str, help="Output directory for analysis artifacts.")
    parser.add_argument("--top-n", type=int, default=10, help="Number of worst hotspots to retain.")
    parser.add_argument("--strict", action="store_true", help="Fail fast on parse/consistency issues.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df, _ = load_ir_input(args.input, strict=args.strict)
    result = analyze_ir(df, top_n=args.top_n)
    (outdir / "ir_analysis.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")

    print(f"Analyzed {result.kpis.tile_count} IR tiles")
    print(f"Vmin={result.kpis.v_actual_min_v:.6f} V, max IR drop={result.kpis.ir_drop_max_mv:.3f} mV")
    print(f"FAIL count={result.kpis.fail_count}")
    if result.kpis.unknown_count:
        print(f"Unknown status count={result.kpis.unknown_count}")
    print(f"Wrote {outdir / 'ir_analysis.json'}")


if __name__ == "__main__":
    main()
