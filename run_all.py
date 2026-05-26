"""
run_all.py

End-to-end demo orchestrator: generate mocks, run IR/EM reports, and validate.

How to run:
  python run_all.py
  python run_all.py --seed 12345 --skip-validation
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from analyze_em import analyze_em
from analyze_ir import analyze_ir
from generate_mock_reports import main as generate_main
from parse_em_report import parse_em_report
from parse_ir_report import parse_ir_report
from report_em import main as report_em_main
from report_ir import main as report_ir_main

PROJECT_ROOT = Path(__file__).resolve().parent
VALIDATION_DIR = PROJECT_ROOT / "validation"
sys.path.insert(0, str(VALIDATION_DIR))
from export_validation_csv import export_validation_csv  # noqa: E402


def run_generate(seed: int, outdir: Path) -> tuple[Path, Path]:
    generate_main(["--outdir", str(outdir), "--seed", str(seed)])
    ir_path = outdir / "mock_ir_report.txt"
    em_path = outdir / "mock_em_report.txt"
    if not ir_path.exists() or not em_path.exists():
        raise FileNotFoundError("Mock report generation did not produce expected files.")
    return ir_path, em_path


def run_ir_pipeline(input_path: Path, outdir: Path, top_n: int) -> dict[str, object]:
    report_ir_main(["--input", str(input_path), "--outdir", str(outdir), "--top-n", str(top_n)])
    df, _ = parse_ir_report(input_path)
    result = analyze_ir(df, top_n=top_n)
    worst = result.worst_by_margin[0] if result.worst_by_margin else None
    return {
        "tile_count": result.kpis.tile_count,
        "fail_count": result.kpis.fail_count,
        "vmin_v": result.kpis.v_actual_min_v,
        "worst_tile": worst.tile_id if worst else None,
        "worst_margin_mv": worst.margin_mv if worst else None,
    }


def run_em_pipeline(input_path: Path, outdir: Path, top_n: int) -> dict[str, object]:
    report_em_main(["--input", str(input_path), "--outdir", str(outdir), "--top-n", str(top_n)])
    df, _ = parse_em_report(input_path)
    result = analyze_em(df, top_n=top_n)
    worst = result.worst_by_margin[0] if result.worst_by_margin else None
    return {
        "tile_count": result.kpis.tile_count,
        "viol_count": result.kpis.viol_count,
        "j_max_a_per_cm2": result.kpis.j_max_a_per_cm2,
        "worst_tile": worst.tile_id if worst else None,
        "worst_margin_pct": worst.margin_pct if worst else None,
    }


def run_validations(ir_input: Path, em_input: Path) -> None:
    scripts = [
        VALIDATION_DIR / "validate_parse_ir.py",
        VALIDATION_DIR / "validate_parse_em.py",
    ]
    for script in scripts:
        completed = subprocess.run([sys.executable, str(script)], cwd=PROJECT_ROOT, check=False)
        if completed.returncode != 0:
            raise SystemExit(completed.returncode)

    export_validation_csv(
        ir_input=ir_input,
        em_input=em_input,
        outdir=VALIDATION_DIR / "output" / "full_grid",
    )


def print_demo_summary(ir_summary: dict[str, object], em_summary: dict[str, object]) -> None:
    print()
    print("=== Demo Summary ===")
    print(
        f"IR: {ir_summary['tile_count']} tiles, FAIL={ir_summary['fail_count']}, "
        f"Vmin={ir_summary['vmin_v']:.6f} V"
    )
    if ir_summary["worst_tile"]:
        print(
            f"    worst={ir_summary['worst_tile']}, margin={ir_summary['worst_margin_mv']:.3f} mV"
        )
    print(
        f"EM: {em_summary['tile_count']} tiles, VIOL={em_summary['viol_count']}, "
        f"Jmax={em_summary['j_max_a_per_cm2']:.3f} A/cm^2"
    )
    if em_summary["worst_tile"]:
        print(
            f"    worst={em_summary['worst_tile']}, margin={em_summary['worst_margin_pct']:.3f} %"
        )
    print()
    print("Reports:")
    print("  out/ir/report.md")
    print("  out/em/report.md")
    print("Validation CSVs:")
    print("  validation/output/full_grid/ir_validation.csv")
    print("  validation/output/full_grid/em_validation.csv")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run full IR/EM demo pipeline.")
    parser.add_argument("--seed", type=int, default=12345, help="Seed for mock report generation.")
    parser.add_argument("--outdir-generated", type=str, default="generated", help="Mock report output dir.")
    parser.add_argument("--outdir-ir", type=str, default="out/ir", help="IR report output dir.")
    parser.add_argument("--outdir-em", type=str, default="out/em", help="EM report output dir.")
    parser.add_argument("--top-n", type=int, default=10, help="Top-N worst tiles in reports.")
    parser.add_argument("--skip-validation", action="store_true", help="Skip validation scripts.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    generated_dir = Path(args.outdir_generated)
    ir_input, em_input = run_generate(args.seed, generated_dir)

    ir_summary = run_ir_pipeline(ir_input, Path(args.outdir_ir), top_n=args.top_n)
    em_summary = run_em_pipeline(em_input, Path(args.outdir_em), top_n=args.top_n)

    if not args.skip_validation:
        run_validations(ir_input, em_input)

    print_demo_summary(ir_summary, em_summary)
    print("Pipeline complete.")


if __name__ == "__main__":
    main()
