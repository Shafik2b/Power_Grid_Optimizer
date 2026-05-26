"""
report_em.py

End-to-end EM reporting: parse -> analyze -> plots + Markdown + CSV summary.

How to run:
  python report_em.py --input generated/mock_em_report.txt --outdir out/em
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_em import EmAnalysisResult, analyze_em
from parse_em_report import ParseReport, parse_em_report


def df_to_grid_matrix(df: pd.DataFrame, value_col: str) -> np.ndarray:
    pivot = df.pivot(index="y", columns="x", values=value_col).sort_index().sort_index(axis=1)
    return pivot.to_numpy()


def plot_em_heatmap(
    df: pd.DataFrame,
    out_path: Path,
    value_col: str = "j_a_per_cm2",
    title: str = "EM Current Density Heatmap (A/cm^2)",
    worst_tiles: pd.DataFrame | None = None,
) -> None:
    matrix = df_to_grid_matrix(df, value_col)
    fig, ax = plt.subplots(figsize=(8, 5))
    image = ax.imshow(matrix, origin="lower", aspect="auto", cmap="viridis")
    ax.set_title(title)
    ax.set_xlabel("x tile index")
    ax.set_ylabel("y tile index")

    if worst_tiles is not None and not worst_tiles.empty:
        ax.scatter(
            worst_tiles["x"],
            worst_tiles["y"],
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


def plot_em_margin_histogram(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(df["margin_pct"], bins=20, color="#4C78A8", edgecolor="white")
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1.5, label="Spec boundary (0%)")
    ax.set_title("EM Margin Distribution")
    ax.set_xlabel("margin_pct")
    ax.set_ylabel("tile count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_summary_table(result: EmAnalysisResult) -> pd.DataFrame:
    k = result.kpis
    summary_rows = [
        {"section": "kpi", "metric": "tile_count", "value": k.tile_count, "unit": "count"},
        {"section": "kpi", "metric": "pass_count", "value": k.pass_count, "unit": "count"},
        {"section": "kpi", "metric": "viol_count", "value": k.viol_count, "unit": "count"},
        {"section": "kpi", "metric": "j_limit_a_per_cm2", "value": k.j_limit_a_per_cm2, "unit": "A/cm^2"},
        {"section": "kpi", "metric": "j_max_a_per_cm2", "value": k.j_max_a_per_cm2, "unit": "A/cm^2"},
        {"section": "kpi", "metric": "j_mean_a_per_cm2", "value": k.j_mean_a_per_cm2, "unit": "A/cm^2"},
        {"section": "kpi", "metric": "margin_min_pct", "value": k.margin_min_pct, "unit": "%"},
        {"section": "kpi", "metric": "margin_mean_pct", "value": k.margin_mean_pct, "unit": "%"},
        {"section": "kpi", "metric": "width_um", "value": k.width_um, "unit": "um"},
        {"section": "kpi", "metric": "thickness_um", "value": k.thickness_um, "unit": "um"},
    ]

    for rank, violator in enumerate(result.worst_by_margin, start=1):
        summary_rows.append(
            {
                "section": "worst_by_margin",
                "metric": f"rank_{rank}",
                "value": violator.tile_id,
                "unit": (
                    f"x={violator.x}, y={violator.y}, j={violator.j_a_per_cm2:.3f} A/cm^2, "
                    f"margin={violator.margin_pct:.3f} %, status={violator.status}"
                ),
            }
        )

    return pd.DataFrame(summary_rows)


def render_em_report_md(df: pd.DataFrame, parse_report: ParseReport, result: EmAnalysisResult) -> str:
    k = result.kpis
    worst = result.worst_by_margin[0] if result.worst_by_margin else None
    lines = [
        "# EM Report",
        "",
        "## Summary",
        f"- Input: `{parse_report.input_path}`",
        f"- Parsed tiles: **{k.tile_count}** ({result.grid_shape[0]} x {result.grid_shape[1]} grid)",
        f"- PASS / VIOL: **{k.pass_count} / {k.viol_count}**",
        f"- Maximum `j_a_per_cm2`: **{k.j_max_a_per_cm2:.3f} A/cm^2**",
        f"- EM limit: **{k.j_limit_a_per_cm2:.3f} A/cm^2**",
        f"- Minimum margin: **{k.margin_min_pct:.3f} %**",
        "",
        "## Top Violators (by margin)",
        "",
        "| Rank | tile_id | x | y | current_ma (mA) | j_a_per_cm2 (A/cm^2) | margin_pct (%) | status |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    if result.worst_by_margin:
        for rank, violator in enumerate(result.worst_by_margin, start=1):
            lines.append(
                f"| {rank} | {violator.tile_id} | {violator.x} | {violator.y} | "
                f"{violator.current_ma:.3f} | {violator.j_a_per_cm2:.3f} | "
                f"{violator.margin_pct:.3f} | {violator.status} |"
            )
    else:
        lines.append("| — | _none_ | — | — | — | — | — | — |")

    lines.extend(
        [
            "",
            "## Plots",
            "",
            "- `em_j_heatmap.png`",
            "- `em_margin_hist.png`",
            "",
            "## Interpretation",
            "",
            "- `current_ma` is in **milliamps (mA)**.",
            "- `width_um` and `thickness_um` are in **micrometers (um)**.",
            "- `j_a_per_cm2` and `j_limit_a_per_cm2` are in **A/cm^2**.",
            "- Current density conversion: `j_a_per_cm2 = current_ma * 1e5 / (width_um * thickness_um)`.",
            "- Margin convention: `margin_pct = (j_limit_a_per_cm2 - j_a_per_cm2) / j_limit_a_per_cm2 * 100`.",
            "- `margin_pct >= 0` means PASS; negative margin means VIOL.",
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
                f"({worst.margin_pct:.3f} %).",
            ]
        )

    if parse_report.warnings:
        lines.extend(["", "### Parse Warnings"])
        for warning in parse_report.warnings:
            lines.append(f"- {warning}")

    return "\n".join(lines) + "\n"


def write_em_outputs(
    outdir: Path,
    df: pd.DataFrame,
    parse_report: ParseReport,
    result: EmAnalysisResult,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    build_summary_table(result).to_csv(outdir / "summary.csv", index=False)
    (outdir / "report.md").write_text(render_em_report_md(df, parse_report, result), encoding="utf-8")
    (outdir / "summary.json").write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    viol_df = df[df["status"] == "VIOL"]
    worst_tiles = viol_df.nsmallest(min(5, len(viol_df)), "margin_pct") if not viol_df.empty else None
    plot_em_heatmap(
        df,
        outdir / "em_j_heatmap.png",
        worst_tiles=worst_tiles,
    )
    plot_em_margin_histogram(df, outdir / "em_margin_hist.png")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate EM report artifacts.")
    parser.add_argument("--input", required=True, type=str, help="Path to mock_em_report.txt")
    parser.add_argument("--outdir", required=True, type=str, help="Output directory for report artifacts.")
    parser.add_argument("--top-n", type=int, default=10, help="Number of worst violators to include.")
    parser.add_argument("--strict", action="store_true", help="Fail fast on parse/consistency issues.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.top_n < 1:
        raise ValueError("--top-n must be >= 1.")

    outdir = Path(args.outdir)

    df, parse_report = parse_em_report(args.input, strict=args.strict)
    result = analyze_em(df, top_n=args.top_n)
    write_em_outputs(outdir, df, parse_report, result)

    print(f"EM report written to {outdir}")
    print(f"Jmax={result.kpis.j_max_a_per_cm2:.3f} A/cm^2, VIOL={result.kpis.viol_count}")
    if result.worst_by_margin:
        worst = result.worst_by_margin[0]
        print(f"Worst tile: {worst.tile_id} at ({worst.x}, {worst.y}), margin={worst.margin_pct:.3f} %")
    else:
        print("No EM violators found.")


if __name__ == "__main__":
    main()
