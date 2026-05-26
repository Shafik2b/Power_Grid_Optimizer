"""
parse_ir_report.py

Parse synthetic IR-drop grid text reports into a typed Pandas DataFrame.

How to run:
  python parse_ir_report.py --input generated/mock_ir_report.txt --outdir out/ir_parse
  python parse_ir_report.py --input out/ir_parse/parsed_ir.csv --outdir out/ir_parse
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import pandas as pd

IR_COLUMNS = [
    "tile_id",
    "cell_id",
    "x",
    "y",
    "layer",
    "v_nom_v",
    "ir_drop_mv",
    "v_actual_v",
    "vmin_spec_v",
    "margin_mv",
    "status",
]

VALID_STATUSES = frozenset({"PASS", "FAIL"})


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


def parse_header_metadata(comment_lines: list[str], strict: bool = False) -> tuple[dict[str, Any], list[str]]:
    metadata: dict[str, Any] = {
        "synthetic": None,
        "data_kind": None,
        "seed": None,
        "units": None,
    }
    warnings: list[str] = []

    for line in comment_lines:
        stripped = line.lstrip("#").strip()
        if stripped.startswith("synthetic="):
            metadata["synthetic"] = stripped.split("=", 1)[1].strip().lower() == "true"
        elif stripped.startswith("DATA_KIND:"):
            metadata["data_kind"] = stripped.split(":", 1)[1].strip()
        elif stripped.startswith("SEED:"):
            seed_text = stripped.split(":", 1)[1].strip()
            try:
                metadata["seed"] = int(seed_text)
            except ValueError:
                message = f"Invalid SEED metadata value: {seed_text!r}"
                if strict:
                    raise ValueError(message) from None
                warnings.append(message)
        elif stripped.startswith("UNITS:"):
            metadata["units"] = stripped.split(":", 1)[1].strip()

    return metadata, warnings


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


def _coerce_ir_dataframe(df: pd.DataFrame, strict: bool = False) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    missing = [col for col in IR_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    extra = [col for col in df.columns if col not in IR_COLUMNS]
    if extra:
        message = f"Unexpected extra columns: {extra}"
        if strict:
            raise ValueError(message)
        warnings.append(message)

    df = df[IR_COLUMNS].copy()
    if len(df) == 0:
        return df, warnings

    df["x"] = df["x"].astype(int)
    df["y"] = df["y"].astype(int)
    for col in ("v_nom_v", "ir_drop_mv", "v_actual_v", "vmin_spec_v", "margin_mv"):
        df[col] = df[col].astype(float)
    for col in ("tile_id", "cell_id", "layer", "status"):
        df[col] = df[col].astype(str)

    if strict and df.isna().any().any():
        raise ValueError("Parsed DataFrame contains missing values.")

    return df, warnings


def load_ir_dataframe(csv_lines: list[str], strict: bool = False) -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    header = csv_lines[0]
    expected_header = ",".join(IR_COLUMNS)
    if header != expected_header:
        message = f"Unexpected CSV header. Expected: {expected_header}. Got: {header}"
        if strict:
            raise ValueError(message)
        warnings.append(message)

    df = pd.read_csv(StringIO("\n".join(csv_lines)))
    coerced, coerce_warnings = _coerce_ir_dataframe(df, strict=strict)
    warnings.extend(coerce_warnings)
    return coerced, warnings


def validate_ir_units_and_consistency(df: pd.DataFrame, strict: bool = False) -> list[str]:
    warnings: list[str] = []
    if len(df) == 0:
        message = "Parsed IR grid contains zero data rows."
        if strict:
            raise ValueError(message)
        warnings.append(message)
        return warnings

    v_calc = df["v_nom_v"] - df["ir_drop_mv"] / 1000.0
    margin_calc = (df["v_actual_v"] - df["vmin_spec_v"]) * 1000.0
    status_calc = df["margin_mv"].apply(lambda m: "PASS" if m >= 0.0 else "FAIL")

    if not v_calc.sub(df["v_actual_v"]).abs().le(1e-6).all():
        warnings.append("v_actual_v does not match v_nom_v - ir_drop_mv/1000 for one or more rows.")
    if not margin_calc.sub(df["margin_mv"]).abs().le(0.01).all():
        warnings.append("margin_mv does not match (v_actual_v - vmin_spec_v)*1000 for one or more rows.")
    if not status_calc.equals(df["status"]):
        warnings.append("status does not match margin sign convention for one or more rows.")

    unknown_statuses = sorted(set(df["status"]) - VALID_STATUSES)
    if unknown_statuses:
        warnings.append(f"Found non-standard status values: {unknown_statuses}")

    if (df["ir_drop_mv"] < 0).any():
        warnings.append("Found negative ir_drop_mv values.")
    if (df["v_actual_v"] > df["v_nom_v"] + 1e-9).any():
        warnings.append("Found v_actual_v greater than v_nom_v.")

    unique_v_nom = df["v_nom_v"].nunique()
    unique_vmin = df["vmin_spec_v"].nunique()
    if unique_v_nom != 1:
        warnings.append(f"Multiple v_nom_v values detected ({unique_v_nom}).")
    if unique_vmin != 1:
        warnings.append(f"Multiple vmin_spec_v values detected ({unique_vmin}).")

    if strict and warnings:
        raise ValueError("; ".join(warnings))

    return warnings


def load_parsed_ir_csv(input_path: str | Path, strict: bool = False) -> tuple[pd.DataFrame, ParseReport]:
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"IR input not found: {path}")

    df_raw = pd.read_csv(path)
    df, load_warnings = _coerce_ir_dataframe(df_raw, strict=strict)
    warnings = load_warnings + validate_ir_units_and_consistency(df, strict=strict)

    parse_report = ParseReport(
        input_path=str(path),
        synthetic=None,
        data_kind=None,
        seed=None,
        units_note=None,
        row_count=len(df),
        warnings=warnings,
    )
    return df, parse_report


def parse_ir_report(input_path: str | Path, strict: bool = False) -> tuple[pd.DataFrame, ParseReport]:
    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"IR input not found: {path}")

    lines = path.read_text(encoding="utf-8").splitlines()
    comment_lines, csv_lines = split_header_and_body(lines)
    metadata, metadata_warnings = parse_header_metadata(comment_lines, strict=strict)
    df, load_warnings = load_ir_dataframe(csv_lines, strict=strict)
    warnings = metadata_warnings + load_warnings + validate_ir_units_and_consistency(df, strict=strict)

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


def load_ir_input(input_path: str | Path, strict: bool = False) -> tuple[pd.DataFrame, ParseReport]:
    path = Path(input_path)
    if path.suffix.lower() == ".csv":
        return load_parsed_ir_csv(path, strict=strict)
    return parse_ir_report(path, strict=strict)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parse IR drop grid text report into a DataFrame.")
    parser.add_argument(
        "--input",
        required=True,
        type=str,
        help="Path to mock_ir_report.txt or parsed_ir.csv",
    )
    parser.add_argument("--outdir", required=True, type=str, help="Output directory for parse artifacts.")
    parser.add_argument("--strict", action="store_true", help="Fail fast on format or consistency issues.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df, report = load_ir_input(args.input, strict=args.strict)
    df.to_csv(outdir / "parsed_ir.csv", index=False)
    (outdir / "parse_report.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    print(f"Parsed {report.row_count} IR rows from {args.input}")
    print(f"Wrote {outdir / 'parsed_ir.csv'}")
    print(f"Wrote {outdir / 'parse_report.json'}")
    if report.warnings:
        print(f"Warnings ({len(report.warnings)}):")
        for warning in report.warnings:
            print(f"  - {warning}")


if __name__ == "__main__":
    main()
