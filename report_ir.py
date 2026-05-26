"""
report_ir.py

End-to-end IR drop reporting: parse -> analyze -> plots + Markdown + CSV summary.

How to run:
  python report_ir.py --input generated/mock_ir_report.txt --outdir out/ir
  python report_ir.py --input out/ir_parse/parsed_ir.csv --outdir out/ir
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_ir import IrAnalysisResult, IrHotspot, analyze_ir
from parse_ir_report import ParseReport, load_ir_input


def df_to_grid_pivot(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    if df[["x", "y"]].drop_duplicates().shape[0] != len(df):
        raise ValueError(
            "Cannot build IR heatmap: duplicate (x, y) coordinates detected. "
            "Ensure one row per tile or filter to a single layer."
        )
    try:
        return df.pivot(index="y", columns="x", values=value_col).sort_index().sort_index(axis=1)
    except ValueError as exc:
        if "duplicate entries" in str(exc).lower():
            raise ValueError(
                "Cannot build IR heatmap: duplicate (x, y) coordinates detected. "
                "Ensure one row per tile or filter to a single layer."
            ) from exc
        raise


def df_to_grid_matrix(df: pd.DataFrame, value_col: str) -> np.ndarray:
    return df_to_grid_pivot(df, value_col).to_numpy()


def _hotspot_coords_for_heatmap(pivot: pd.DataFrame, hotspots: pd.DataFrame) -> tuple[list[int], list[int]]:
    x_to_idx = {int(x): idx for idx, x in enumerate(pivot.columns)}
    y_to_idx = {int(y): idx for idx, y in enumerate(pivot.index)}
    xs = [x_to_idx[int(x)] for x in hotspots["x"]]
    ys = [y_to_idx[int(y)] for y in hotspots["y"]]
    return xs, ys


def plot_ir_heatmap(
    df: pd.DataFrame,
    out_path: Path,
    value_col: str = "ir_drop_mv",
    title: str = "IR Drop Heatmap (mV)",
    worst_tiles: pd.DataFrame | None = None,
) -> None:
    pivot = df_to_grid_pivot(df, value_col)
    matrix = pivot.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("x tile index")
    ax.set_ylabel("y tile index")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(y) for y in pivot.index])

    if worst_tiles is not None and not worst_tiles.empty:
        xs, ys = _hotspot_coords_for_heatmap(pivot, worst_tiles)
        ax.scatter(
            xs,
            ys,
            s=80,
            facecolors="none",
            edgecolors="red",
            linewidths=1.5,
            label="worst tiles",
        )
        ax.legend(loc="upper left")

    fig.colorbar(image, ax=ax, label=value_col)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_margin_histogram(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["margin_mv"], bins=20, color="#4C78A8", edgecolor="white")
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1.5, label="Spec boundary (0 mV)")
    ax.set_title("IR Margin Distribution")
    ax.set_xlabel("margin_mv")
    ax.set_ylabel("tile count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _hotspot_table_rows(hotspots: list[IrHotspot]) -> list[str]:
    rows: list[str] = []
    for rank, hotspot in enumerate(hotspots, start=1):
        rows.append(
            f"| {rank} | {hotspot.tile_id} | {hotspot.x} | {hotspot.y} | "
            f"{hotspot.v_actual_v:.6f} | {hotspot.ir_drop_mv:.3f} | "
            f"{hotspot.margin_mv:.3f} | {hotspot.status} |"
        )
    return rows


def build_summary_table(result: IrAnalysisResult) -> pd.DataFrame:
    k = result.kpis
    summary_rows = [
        {"section": "kpi", "metric": "tile_count", "value": k.tile_count, "unit": "count"},
        {"section": "kpi", "metric": "pass_count", "value": k.pass_count, "unit": "count"},
        {"section": "kpi", "metric": "fail_count", "value": k.fail_count, "unit": "count"},
        {"section": "kpi", "metric": "unknown_count", "value": k.unknown_count, "unit": "count"},
        {"section": "kpi", "metric": "v_nom_v", "value": k.v_nom_v, "unit": "V"},
        {"section": "kpi", "metric": "vmin_spec_v", "value": k.vmin_spec_v, "unit": "V"},
        {"section": "kpi", "metric": "v_actual_min_v", "value": k.v_actual_min_v, "unit": "V"},
        {"section": "kpi", "metric": "v_actual_max_v", "value": k.v_actual_max_v, "unit": "V"},
        {"section": "kpi", "metric": "ir_drop_max_mv", "value": k.ir_drop_max_mv, "unit": "mV"},
        {"section": "kpi", "metric": "ir_drop_mean_mv", "value": k.ir_drop_mean_mv, "unit": "mV"},
        {"section": "kpi", "metric": "margin_min_mv", "value": k.margin_min_mv, "unit": "mV"},
        {"section": "kpi", "metric": "margin_mean_mv", "value": k.margin_mean_mv, "unit": "mV"},
    ]

    for rank, hotspot in enumerate(result.worst_by_margin, start=1):
        summary_rows.append(
            {
                "section": "worst_by_margin",
                "metric": f"rank_{rank}",
                "value": hotspot.tile_id,
                "unit": (
                    f"x={hotspot.x}, y={hotspot.y}, v_actual={hotspot.v_actual_v:.6f} V, "
                    f"ir_drop={hotspot.ir_drop_mv:.3f} mV, margin={hotspot.margin_mv:.3f} mV, "
                    f"status={hotspot.status}"
                ),
            }
        )

    for rank, hotspot in enumerate(result.worst_by_ir_drop, start=1):
        summary_rows.append(
            {
                "section": "worst_by_ir_drop",
                "metric": f"rank_{rank}",
                "value": hotspot.tile_id,
                "unit": (
                    f"x={hotspot.x}, y={hotspot.y}, v_actual={hotspot.v_actual_v:.6f} V, "
                    f"ir_drop={hotspot.ir_drop_mv:.3f} mV, margin={hotspot.margin_mv:.3f} mV, "
                    f"status={hotspot.status}"
                ),
            }
        )

    return pd.DataFrame(summary_rows)


def render_ir_report_md(df: pd.DataFrame, parse_report: ParseReport, result: IrAnalysisResult) -> str:
    k = result.kpis
    worst = result.worst_by_margin[0] if result.worst_by_margin else None
    unknown_note = f" / unknown **{k.unknown_count}**" if k.unknown_count else ""
    lines = [
        "# IR Drop Report",
        "",
        "## Summary",
        f"- Input: `{parse_report.input_path}`",
        f"- Parsed tiles: **{k.tile_count}** ({result.grid_shape[0]} x {result.grid_shape[1]} grid)",
        f"- PASS / FAIL{unknown_note}: **{k.pass_count} / {k.fail_count}**",
        f"- Minimum `v_actual_v`: **{k.v_actual_min_v:.6f} V**",
        f"- Maximum `ir_drop_mv`: **{k.ir_drop_max_mv:.3f} mV**",
        f"- Minimum margin: **{k.margin_min_mv:.3f} mV**",
        "",
        "## Top Hotspots (by margin)",
        "",
        "| Rank | tile_id | x | y | v_actual_v (V) | ir_drop_mv (mV) | margin_mv (mV) | status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    lines.extend(_hotspot_table_rows(result.worst_by_margin))

    lines.extend(
        [
            "",
            "## Top Hotspots (by IR drop)",
            "",
            "| Rank | tile_id | x | y | v_actual_v (V) | ir_drop_mv (mV) | margin_mv (mV) | status |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    lines.extend(_hotspot_table_rows(result.worst_by_ir_drop))

    lines.extend(
        [
            "",
            "## Plots",
            "",
            "- `ir_heatmap.png`",
            "- `ir_margin_hist.png`",
            "",
            "## Interpretation",
            "",
            "- `v_nom_v`, `v_actual_v`, and `vmin_spec_v` are in **volts (V)**.",
            "- `ir_drop_mv` and `margin_mv` are in **millivolts (mV)**.",
            "- Margin convention: `margin_mv = (v_actual_v - vmin_spec_v) * 1000`.",
            "- `margin_mv >= 0` means PASS; negative margin means FAIL against `vmin_spec_v`.",
            "- Parsed metadata:",
            f"  - synthetic={parse_report.synthetic}",
            f"  - data_kind={parse_report.data_kind}",
            f"  - seed={parse_report.seed}",
            f"  - units={parse_report.units_note}",
            "",
            "### Assumptions",
        ]
    )
    for assumption in result.assumptions:
        lines.append(f"- {assumption}")

    if worst:
        lines.extend(
            [
                "",
                "### Worst Tile",
                f"- `{worst.tile_id}` at (x={worst.x}, y={worst.y}) has the lowest margin "
                f"({worst.margin_mv:.3f} mV).",
            ]
        )

    if result.warnings:
        lines.extend(["", "### Analysis Warnings"])
        for warning in result.warnings:
            lines.append(f"- {warning}")

    if parse_report.warnings:
        lines.extend(["", "### Parse Warnings"])
        for warning in parse_report.warnings:
            lines.append(f"- {warning}")

    return "\n".join(lines) + "\n"


def write_ir_outputs(
    outdir: Path,
    df: pd.DataFrame,
    parse_report: ParseReport,
    result: IrAnalysisResult,
    top_n: int = 10,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    build_summary_table(result).to_csv(outdir / "summary.csv", index=False)
    (outdir / "report.md").write_text(render_ir_report_md(df, parse_report, result), encoding="utf-8")
    (outdir / "summary.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")

    marker_count = min(top_n, len(df))
    worst_for_plot = df.nsmallest(marker_count, "margin_mv") if marker_count else None
    plot_ir_heatmap(df, outdir / "ir_heatmap.png", worst_tiles=worst_for_plot)
    plot_margin_histogram(df, outdir / "ir_margin_hist.png")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate IR drop report artifacts.")
    parser.add_argument(
        "--input",
        required=True,
        type=str,
        help="Path to mock_ir_report.txt or parsed_ir.csv",
    )
    parser.add_argument("--outdir", required=True, type=str, help="Output directory for report artifacts.")
    parser.add_argument("--top-n", type=int, default=10, help="Number of worst hotspots to include.")
    parser.add_argument("--strict", action="store_true", help="Fail fast on parse/consistency issues.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outdir = Path(args.outdir)

    df, parse_report = load_ir_input(args.input, strict=args.strict)
    result = analyze_ir(df, top_n=args.top_n)
    write_ir_outputs(outdir, df, parse_report, result, top_n=args.top_n)

    print(f"IR report written to {outdir}")
    print(f"Vmin={result.kpis.v_actual_min_v:.6f} V, FAIL={result.kpis.fail_count}")
    if result.kpis.unknown_count:
        print(f"Unknown status count={result.kpis.unknown_count}")
    if result.worst_by_margin:
        worst = result.worst_by_margin[0]
        print(f"Worst tile: {worst.tile_id} at ({worst.x}, {worst.y}), margin={worst.margin_mv:.3f} mV")
    else:
        print("No hotspots available (empty grid).")


if __name__ == "__main__":
    main()
