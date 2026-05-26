"""
parse_em_report.py

Parse synthetic EM grid text reports into a typed Pandas DataFrame.

How to run:
  python parse_em_report.py --input generated/mock_em_report.txt --outdir out/em_parse
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

EM_COLUMNS = [
    "tile_id",
    "wire_id",
    "x",
    "y",
    "layer",
    "current_ma",
    "width_um",
    "thickness_um",
    "j_a_per_cm2",
    "j_limit_a_per_cm2",
    "margin_pct",
    "status",
]


@dataclass
class ParseReport:
    input_path: str
    synthetic: bool | None
    data_kind: str | None
    seed: int | None
    units_note: str | None
    row_count: int
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def parse_header_metadata(comment_lines: list[str]) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "synthetic": None,
        "data_kind": None,
        "seed": None,
        "units": None,
    }

    for line in comment_lines:
        stripped = line.lstrip("#").strip()
        if stripped.startswith("synthetic="):
            metadata["synthetic"] = stripped.split("=", 1)[1].strip().lower() == "true"
        elif stripped.startswith("DATA_KIND:"):
            metadata["data_kind"] = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("SEED:"):
            metadata["seed"] = int(stripped.split(":", 1)[1].strip())
        elif stripped.startswith("UNITS:"):
            metadata["units"] = stripped.split(":", 1)[1].strip()

    return metadata


def split_header_and_body(lines: list[str]) -> tuple[list[str], list[str]]:
    comment_lines: list[str] = []
    csv_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            comment_lines.append(stripped)
            continue
        csv_lines.append(stripped)

    if not csv_lines:
        raise ValueError("No CSV header/body found in input file.")

    return comment_lines, csv_lines


def load_em_dataframe(csv_lines: list[str], strict: bool = False) -> pd.DataFrame:
    df = pd.read_csv(StringIO("\n".join(csv_lines)))
    missing = [col for col in EM_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[EM_COLUMNS].copy()
    df["x"] = df["x"].astype(int)
    df["y"] = df["y"].astype(int)
    for col in (
        "current_ma",
        "width_um",
        "thickness_um",
        "j_a_per_cm2",
        "j_limit_a_per_cm2",
        "margin_pct",
    ):
        df[col] = df[col].astype(float)
    for col in ("tile_id", "wire_id", "layer", "status"):
        df[col] = df[col].astype(str)

    if strict and df.isna().any().any():
        raise ValueError("Parsed DataFrame contains missing values.")

    return df


J_REL_TOL = 1e-3  # 0.1% relative tolerance on j_a_per_cm2 vs current/geometry


def validate_em_units_and_consistency(df: pd.DataFrame, strict: bool = False) -> list[str]:
    warnings: list[str] = []

    if df.empty:
        warnings.append("Parsed DataFrame is empty.")
        if strict:
            raise ValueError("; ".join(warnings))
        return warnings

    j_calc = df["current_ma"] * 1e5 / (df["width_um"] * df["thickness_um"])
    margin_calc = (df["j_limit_a_per_cm2"] - df["j_a_per_cm2"]) / df["j_limit_a_per_cm2"] * 100.0
    status_calc = margin_calc.apply(lambda m: "PASS" if m >= 0.0 else "VIOL")

    j_rel_err = (j_calc - df["j_a_per_cm2"]).abs() / j_calc.abs().clip(lower=1.0)
    if not j_rel_err.le(J_REL_TOL).all():
        warnings.append("j_a_per_cm2 does not match current/geometry conversion for one or more rows.")
    if not margin_calc.sub(df["margin_pct"]).abs().le(0.01).all():
        warnings.append("margin_pct does not match (j_limit - j)/j_limit*100 for one or more rows.")
    if not status_calc.equals(df["status"]):
        warnings.append("status does not match recalculated margin sign convention for one or more rows.")

    unknown_status = ~df["status"].isin(["PASS", "VIOL"])
    if unknown_status.any():
        unknown_values = sorted(df.loc[unknown_status, "status"].unique().tolist())
        warnings.append(f"Unexpected status values detected: {unknown_values}.")
    status_total = int((df["status"] == "PASS").sum() + (df["status"] == "VIOL").sum())
    if status_total != len(df):
        warnings.append(f"Status counts do not sum to row_count ({status_total} vs {len(df)}).")

    if (df["width_um"] <= 0).any() or (df["thickness_um"] <= 0).any():
        warnings.append("Found non-positive EM geometry values.")
    if (df["current_ma"] <= 0).any():
        warnings.append("Found non-positive current_ma values.")

    if df["j_limit_a_per_cm2"].nunique() != 1:
        warnings.append(f"Multiple j_limit_a_per_cm2 values detected ({df['j_limit_a_per_cm2'].nunique()}).")
    if df["width_um"].nunique() != 1:
        warnings.append(f"Multiple width_um values detected ({df['width_um'].nunique()}).")
    if df["thickness_um"].nunique() != 1:
        warnings.append(f"Multiple thickness_um values detected ({df['thickness_um'].nunique()}).")

    if strict and warnings:
        raise ValueError("; ".join(warnings))

    return warnings


def parse_em_report(input_path: str | Path, strict: bool = False) -> tuple[pd.DataFrame, ParseReport]:
    path = Path(input_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    comment_lines, csv_lines = split_header_and_body(lines)
    metadata = parse_header_metadata(comment_lines)

    warnings: list[str] = []
    expected_header = ",".join(EM_COLUMNS)
    if csv_lines[0] != expected_header:
        message = f"Unexpected CSV header. Expected: {expected_header}. Got: {csv_lines[0]}"
        if strict:
            raise ValueError(message)
        warnings.append(message)

    df = load_em_dataframe(csv_lines, strict=strict)
    warnings.extend(validate_em_units_and_consistency(df, strict=strict))

    parse_report = ParseReport(
        input_path=str(path),
        synthetic=metadata["synthetic"],
        data_kind=metadata["data_kind"],
        seed=metadata["seed"],
        units_note=metadata["units"],
        row_count=len(df),
        warnings=warnings,
    )
    return df, parse_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse EM grid text report into a DataFrame.")
    parser.add_argument("--input", required=True, type=str, help="Path to mock_em_report.txt")
    parser.add_argument("--outdir", required=True, type=str, help="Output directory for parse artifacts.")
    parser.add_argument("--strict", action="store_true", help="Fail fast on format or consistency issues.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df, report = parse_em_report(args.input, strict=args.strict)
    df.to_csv(outdir / "parsed_em.csv", index=False)
    (outdir / "parse_report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    print(f"Parsed {report.row_count} EM rows from {args.input}")
    print(f"Wrote {outdir / 'parsed_em.csv'}")
    print(f"Wrote {outdir / 'parse_report.json'}")
    if report.warnings:
        print(f"Warnings ({len(report.warnings)}):")
        for warning in report.warnings:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()
