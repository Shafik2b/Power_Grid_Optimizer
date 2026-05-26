"""
analyze_em.py

Compute EM KPIs and worst violators from a parsed EM grid DataFrame.

How to run:
  python analyze_em.py --input generated/mock_em_report.txt --outdir out/em_analyze
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from parse_em_report import parse_em_report


@dataclass
class EmKpis:
    tile_count: int
    pass_count: int
    viol_count: int
    j_limit_a_per_cm2: float
    j_max_a_per_cm2: float
    j_mean_a_per_cm2: float
    margin_min_pct: float
    margin_mean_pct: float
    width_um: float
    thickness_um: float


@dataclass
class EmViolator:
    tile_id: str
    wire_id: str
    x: int
    y: int
    layer: str
    current_ma: float
    j_a_per_cm2: float
    j_limit_a_per_cm2: float
    margin_pct: float
    status: str


@dataclass
class EmAnalysisResult:
    kpis: EmKpis
    worst_by_margin: list[EmViolator]
    worst_by_current_density: list[EmViolator]
    grid_shape: tuple[int, int]
    assumptions: list[str] = field(default_factory=list)


def _row_to_violator(row: pd.Series) -> EmViolator:
    return EmViolator(
        tile_id=str(row["tile_id"]),
        wire_id=str(row["wire_id"]),
        x=int(row["x"]),
        y=int(row["y"]),
        layer=str(row["layer"]),
        current_ma=float(row["current_ma"]),
        j_a_per_cm2=float(row["j_a_per_cm2"]),
        j_limit_a_per_cm2=float(row["j_limit_a_per_cm2"]),
        margin_pct=float(row["margin_pct"]),
        status=str(row["status"]),
    )


def compute_em_kpis(df: pd.DataFrame) -> EmKpis:
    if df.empty:
        raise ValueError("Cannot compute EM KPIs from an empty DataFrame.")

    status_counts = df["status"].value_counts()
    return EmKpis(
        tile_count=len(df),
        pass_count=int(status_counts.get("PASS", 0)),
        viol_count=int(status_counts.get("VIOL", 0)),
        j_limit_a_per_cm2=float(df["j_limit_a_per_cm2"].iloc[0]),
        j_max_a_per_cm2=float(df["j_a_per_cm2"].max()),
        j_mean_a_per_cm2=float(df["j_a_per_cm2"].mean()),
        margin_min_pct=float(df["margin_pct"].min()),
        margin_mean_pct=float(df["margin_pct"].mean()),
        width_um=float(df["width_um"].iloc[0]),
        thickness_um=float(df["thickness_um"].iloc[0]),
    )


def select_worst_violators(
    df: pd.DataFrame,
    top_n: int = 10,
) -> tuple[list[EmViolator], list[EmViolator]]:
    viol_df = df[df["status"] == "VIOL"]
    if viol_df.empty:
        return [], []

    by_margin = [_row_to_violator(row) for _, row in viol_df.nsmallest(top_n, "margin_pct").iterrows()]
    by_j = [_row_to_violator(row) for _, row in viol_df.nlargest(top_n, "j_a_per_cm2").iterrows()]
    return by_margin, by_j


def infer_grid_shape(df: pd.DataFrame) -> tuple[int, int]:
    nx = int(df["x"].max()) + 1
    ny = int(df["y"].max()) + 1
    expected = nx * ny
    if len(df) != expected:
        raise ValueError(f"Incomplete grid: expected {expected} tiles, found {len(df)}.")
    if df[["x", "y"]].drop_duplicates().shape[0] != len(df):
        raise ValueError("Duplicate (x, y) coordinates detected in EM grid.")
    return nx, ny


def analyze_em(df: pd.DataFrame, top_n: int = 10) -> EmAnalysisResult:
    if top_n < 1:
        raise ValueError("--top-n must be >= 1.")

    grid_shape = infer_grid_shape(df)
    kpis = compute_em_kpis(df)
    worst_by_margin, worst_by_current_density = select_worst_violators(df, top_n=top_n)
    assumptions = [
        "Worst-case metrics are computed over extracted grid tiles only.",
        "Steady-state EM check with uniform rectangular strap cross-section.",
        "No temperature, pulse duty, or length derating is modeled.",
        "Margin sign convention: margin_pct = (j_limit - j)/j_limit*100.",
    ]
    return EmAnalysisResult(
        kpis=kpis,
        worst_by_margin=worst_by_margin,
        worst_by_current_density=worst_by_current_density,
        grid_shape=grid_shape,
        assumptions=assumptions,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze parsed EM grid report.")
    parser.add_argument("--input", required=True, type=str, help="Path to mock_em_report.txt")
    parser.add_argument("--outdir", required=True, type=str, help="Output directory for analysis artifacts.")
    parser.add_argument("--top-n", type=int, default=10, help="Number of worst violators to retain.")
    parser.add_argument("--strict", action="store_true", help="Fail fast on parse/consistency issues.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df, parse_report = parse_em_report(args.input, strict=args.strict)
    result = analyze_em(df, top_n=args.top_n)
    payload = {"analysis": asdict(result), "parse_report": asdict(parse_report)}
    (outdir / "em_analysis.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Analyzed {result.kpis.tile_count} EM tiles")
    print(f"Jmax={result.kpis.j_max_a_per_cm2:.3f} A/cm^2, VIOL count={result.kpis.viol_count}")
    print(f"Wrote {outdir / 'em_analysis.json'}")


if __name__ == "__main__":
    main()
