"""
generate_mock_reports.py

Generates deterministic, synthetic (mock) EDA text outputs for interview/demo parsing.

Outputs (written into --outdir):
  - mock_ir_report.txt  (IR drop grid in mV, voltages in V)
  - mock_em_report.txt  (EM grid with current density in A/cm^2)

How to run:
  python generate_mock_reports.py --outdir . --seed 12345
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List


@dataclass(frozen=True)
class IrGridConfig:
    nx: int
    ny: int
    seed: int
    layer: str
    v_nom_v: float
    vmin_spec_v: float


@dataclass(frozen=True)
class EmGridConfig:
    nx: int
    ny: int
    seed: int
    layer: str
    j_limit_a_per_cm2: float
    width_um: float
    thickness_um: float


def _make_rng(seed: int) -> random.Random:
    # Keep determinism scoped: one RNG per file-type.
    return random.Random(seed)


def _tile_ids_ir(x: int, y: int, layer: str) -> tuple[str, str]:
    # Match existing mock format:
    #   TILE_X{X}_Y{Y}_LM1
    #   CELL_M1_X{X}_Y{Y}
    tile_id = f"TILE_X{x}_Y{y}_L{layer}"
    cell_id = f"CELL_{layer}_X{x}_Y{y}"
    return tile_id, cell_id


def _tile_ids_em(x: int, y: int, layer: str) -> tuple[str, str]:
    # Match existing mock format:
    #   TILE_X{X}_Y{Y}_LM1
    #   WIRE_M1_X{X}_Y{Y}
    tile_id = f"TILE_X{x}_Y{y}_L{layer}"
    wire_id = f"WIRE_{layer}_X{x}_Y{y}"
    return tile_id, wire_id


def generate_ir_grid_rows(config: IrGridConfig, rng: random.Random) -> List[List[str]]:
    """
    Returns rows (as list of string cells) matching mock_ir_report.txt CSV columns.
    """
    rows: List[List[str]] = []

    # Synthetic pattern: IR rises with distance from a left-edge power entry,
    # plus localized congestion blobs (more realistic than a corner-only gradient).
    entry_x = 0.0
    entry_y = (config.ny - 1) / 2.0
    scale = max(config.nx, config.ny)

    for y in range(config.ny):
        for x in range(config.nx):
            dist = math.hypot(x - entry_x, y - entry_y) / scale
            base_drop = 20.0 + 45.0 * (dist ** 1.05)

            # Primary congestion near high-current logic block (not grid corner).
            blob_primary = 54.0 * math.exp(-((x - 11) ** 2 + (y - 7) ** 2) / 6.0)
            blob_secondary = 22.0 * math.exp(-((x - 6) ** 2 + (y - 3) ** 2) / 4.0)

            ir_drop_mv = base_drop + blob_primary + blob_secondary + rng.uniform(-5.0, 5.0)
            ir_drop_mv = max(0.0, ir_drop_mv)

            v_actual_v = config.v_nom_v - (ir_drop_mv / 1000.0)
            margin_mv = (v_actual_v - config.vmin_spec_v) * 1000.0
            status = "PASS" if margin_mv >= 0.0 else "FAIL"

            tile_id, cell_id = _tile_ids_ir(x, y, config.layer)
            rows.append(
                [
                    tile_id,
                    cell_id,
                    str(x),
                    str(y),
                    config.layer,
                    f"{config.v_nom_v:.6f}",
                    f"{ir_drop_mv:.3f}",
                    f"{v_actual_v:.6f}",
                    f"{config.vmin_spec_v:.6f}",
                    f"{margin_mv:.3f}",
                    status,
                ]
            )

    return rows


def generate_em_grid_rows(config: EmGridConfig, rng: random.Random) -> List[List[str]]:
    """
    Returns rows (as list of string cells) matching mock_em_report.txt CSV columns.
    """
    rows: List[List[str]] = []

    w_um = config.width_um
    t_um = config.thickness_um

    if w_um <= 0 or t_um <= 0:
        raise ValueError("EM geometry must be positive (width_um, thickness_um).")

    # area_cm^2 = (w_um * 1e-4 cm/um) * (t_um * 1e-4 cm/um) = w_um*t_um*1e-8
    # j = I_A / area_cm^2 = (I_mA*1e-3) / (w*t*1e-8) = I_mA * 1e5 / (w*t)
    j_from_current = 1e5 / (w_um * t_um)

    entry_x = 0.0
    entry_y = (config.ny - 1) / 2.0
    scale = max(config.nx, config.ny)

    for y in range(config.ny):
        for x in range(config.nx):
            dist = math.hypot(x - entry_x, y - entry_y) / scale
            base_current = 0.62 + 0.55 * (dist ** 1.05)

            blob_primary = 0.62 * math.exp(-((x - 11) ** 2 + (y - 7) ** 2) / 6.0)
            blob_secondary = 0.28 * math.exp(-((x - 6) ** 2 + (y - 3) ** 2) / 4.0)

            current_ma = base_current + blob_primary + blob_secondary + rng.uniform(-0.08, 0.08)
            current_ma = max(0.5, min(2.8, current_ma))
            current_ma = round(current_ma, 3)

            j_a_per_cm2 = current_ma * j_from_current
            margin_pct = (config.j_limit_a_per_cm2 - j_a_per_cm2) / config.j_limit_a_per_cm2 * 100.0
            j_a_per_cm2 = round(j_a_per_cm2, 3)
            margin_pct = round(margin_pct, 3)
            status = "PASS" if margin_pct >= 0.0 else "VIOL"

            tile_id, wire_id = _tile_ids_em(x, y, config.layer)
            rows.append(
                [
                    tile_id,
                    wire_id,
                    str(x),
                    str(y),
                    config.layer,
                    f"{current_ma:.3f}",
                    f"{config.width_um:.6f}",
                    f"{config.thickness_um:.6f}",
                    f"{j_a_per_cm2:.3f}",
                    f"{config.j_limit_a_per_cm2:.3f}",
                    f"{margin_pct:.3f}",
                    status,
                ]
            )

    return rows


def write_ir_report(
    out_path: Path,
    config: IrGridConfig,
    rows: Iterable[List[str]],
) -> None:
    header = [
        "# synthetic=true",
        "# DATA_KIND: IR_DROP_GRID_SYNTHETIC",
        f"# SEED: {config.seed}",
        "# UNITS: Voltages in V; IR drop and margin in mV.",
        "# NOTE: Values are deterministic mock data for interview/demo parsing.",
        "tile_id,cell_id,x,y,layer,v_nom_v,ir_drop_mv,v_actual_v,vmin_spec_v,margin_mv,status",
    ]
    out_path.write_text("\n".join(header) + "\n", encoding="utf-8")

    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(",".join(r) + "\n")


def write_em_report(
    out_path: Path,
    config: EmGridConfig,
    rows: Iterable[List[str]],
) -> None:
    header = [
        "# synthetic=true",
        "# DATA_KIND: EM_GRID_SYNTHETIC",
        f"# SEED: {config.seed}",
        "# UNITS: Current density in A/cm^2; current in mA; geometry in um; margin_pct positive means safe.",
        "# NOTE: Values are deterministic mock data for interview/demo parsing.",
        "tile_id,wire_id,x,y,layer,current_ma,width_um,thickness_um,j_a_per_cm2,j_limit_a_per_cm2,margin_pct,status",
    ]
    out_path.write_text("\n".join(header) + "\n", encoding="utf-8")

    with out_path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(",".join(r) + "\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic IR drop and EM mock reports.")
    p.add_argument("--outdir", required=True, type=str, help="Output directory for mock reports.")
    p.add_argument("--seed", type=int, default=12345, help="Seed for deterministic mock data.")
    p.add_argument("--nx", type=int, default=16, help="Grid x tiles (0..nx-1).")
    p.add_argument("--ny", type=int, default=12, help="Grid y tiles (0..ny-1).")
    p.add_argument("--layer", type=str, default="M1", help="Layer name used in IDs and rows.")

    # IR knobs (defaults match your current mock headers’ meaning).
    p.add_argument("--v-nom-v", type=float, default=1.0, help="Nominal voltage in V.")
    p.add_argument("--vmin-spec-v", type=float, default=0.9, help="Vmin spec threshold in V.")

    # EM knobs.
    p.add_argument("--j-limit-a-per-cm2", type=float, default=2.5e6, help="EM current density limit in A/cm^2.")
    p.add_argument("--width-um", type=float, default=0.8, help="Conductor width in um.")
    p.add_argument("--thickness-um", type=float, default=0.08, help="Conductor thickness in um.")

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    if args.nx <= 0 or args.ny <= 0:
        raise ValueError("--nx and --ny must be positive.")

    ir_cfg = IrGridConfig(
        nx=args.nx,
        ny=args.ny,
        seed=args.seed,
        layer=args.layer,
        v_nom_v=args.v_nom_v,
        vmin_spec_v=args.vmin_spec_v,
    )
    em_cfg = EmGridConfig(
        nx=args.nx,
        ny=args.ny,
        seed=args.seed,
        layer=args.layer,
        j_limit_a_per_cm2=args.j_limit_a_per_cm2,
        width_um=args.width_um,
        thickness_um=args.thickness_um,
    )

    rng_ir = _make_rng(args.seed)
    rng_em = _make_rng(args.seed + 1)

    ir_rows = generate_ir_grid_rows(ir_cfg, rng_ir)
    em_rows = generate_em_grid_rows(em_cfg, rng_em)

    write_ir_report(outdir / "mock_ir_report.txt", ir_cfg, ir_rows)
    write_em_report(outdir / "mock_em_report.txt", em_cfg, em_rows)

    print(f"Wrote {outdir / 'mock_ir_report.txt'} ({len(ir_rows)} rows)")
    print(f"Wrote {outdir / 'mock_em_report.txt'} ({len(em_rows)} rows)")


if __name__ == "__main__":
    main()

