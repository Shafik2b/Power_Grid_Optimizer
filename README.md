# Power Grid Optimizer

Python automation for **IR drop** and **EM** signoff-style analysis from synthetic EDA text grid reports. Built for interview/demo use with a clear `parse -> analyze -> report` structure.

All input data in this repo is **synthetic** and labeled as such. It is not measured or signoff data.

## Quick start

```bash
pip install -r requirements.txt
python run_all.py
```

This will:
1. Generate mock IR and EM grid reports in `generated/`
2. Produce IR and EM reports in `out/ir/` and `out/em/`
3. Run parse validations and export visual validation CSVs

## Manual commands

Generate mock reports:

```bash
python generate_mock_reports.py --outdir generated --seed 12345
```

IR pipeline:

```bash
python report_ir.py --input generated/mock_ir_report.txt --outdir out/ir
```

EM pipeline:

```bash
python report_em.py --input generated/mock_em_report.txt --outdir out/em
```

Validation:

```bash
python validation/validate_parse_ir.py
python validation/validate_parse_em.py
python validation/export_validation_csv.py --ir-input generated/mock_ir_report.txt --em-input generated/mock_em_report.txt --outdir validation/output/full_grid
```

## Project layout

```text
generate_mock_reports.py   # synthetic IR/EM text report generator
parse_ir_report.py         # IR parse layer
analyze_ir.py              # IR analyze layer
report_ir.py               # IR report layer (+ orchestration)
parse_em_report.py         # EM parse layer
analyze_em.py              # EM analyze layer
report_em.py               # EM report layer (+ orchestration)
run_all.py                 # end-to-end demo runner
validation/                # parse validation scripts and fixtures
generated/                 # mock input reports
out/                       # generated report artifacts (gitignored)
```

## Outputs

Each report directory contains:
- `report.md` — summary, top hotspots/violators, interpretation
- `summary.csv` — KPIs and ranked worst tiles
- `summary.json` — machine-readable analysis result
- heatmap PNG — spatial metric map
- histogram PNG — margin distribution with spec boundary

Validation exports (`validation/output/`) include parsed vs recomputed columns for visual checking.

## Units and conventions

**IR**
- Voltages: `V`
- IR drop and margin: `mV`
- `margin_mv = (v_actual_v - vmin_spec_v) * 1000`
- `margin_mv >= 0` → `PASS`, else `FAIL`

**EM**
- Current: `mA`
- Geometry: `um`
- Current density: `A/cm^2`
- `j_a_per_cm2 = current_ma * 1e5 / (width_um * thickness_um)`
- `margin_pct = (j_limit - j) / j_limit * 100`
- `margin_pct >= 0` → `PASS`, else `VIOL`

## Interview talking points

- Parser robustness: header metadata extraction, typed DataFrame load, `--strict` mode
- Unit sanity checks before KPI computation
- Worst-case extraction over parsed grid tiles (not full simulator replay)
- Easy extension path: swap synthetic text inputs for real Synopsys-style tool exports

## Assumptions

- Steady-state, grid-tile worst-case view
- Uniform EM strap cross-section in mock data
- No temperature, pulse duty, or length derating modeled in this demo scope
