# Replication package: JCE revision (December 2026)

**Paper:** *Economic Sanctions, Firm Performance, and Selective Opacity: Evidence from Russia after 2022*
**Authors:** Liliya Mergaliyeva and Sanzhar Mergaliyev
**Journal:** Journal of Comparative Economics (revision)

This folder reproduces every new result added in the revision: the selection analysis (Section 4.5, Table 2, Figure 2), the alternative difference-in-differences estimators (Section 5.2, Table 4, Figure 6), and the direct test of competitive reallocation (Section 7.6, Table 10). The original analysis code is in [`../original_analysis`](../original_analysis).

## Quick start

```bash
pip install -r requirements.txt
python run_all.py            # downloads data (~6.5 GB), then runs every step (~25 minutes on a laptop)
```

If you already have the RFSD files, point to them and skip the download:

```bash
RFSD_DIR=/path/to/RFSD python run_all.py --skip-download
```

## Data

| Data | Source | How to obtain | In this repository? |
|---|---|---|---|
| Russian Financial Statements Database (RFSD), 2014–2025 | Bondarkov, Ledenev and Skougarevskiy (2025); Hugging Face dataset `irlspbru/RFSD` | `code/00_download_rfsd.py` | No (public, ~6.2 GB; see the dataset page for its licence) |
| Western-designated Russian firms (4,734 INNs) | OpenSanctions extract used in the paper | included | `data/sanctioned_inns.csv` |
| KSE Institute #LeaveRussia database (4,338 companies, snapshot 5 Dec 2026) | https://leave-russia.org | `code/00_download_kse.py` | No (terms of redistribution not stated; available from the authors on request) |
| KSE industry → OKVED crosswalk | authors | included | `data/crosswalk_kse_industry_to_okved.csv` |

`data/sanctioned_inns.csv` has one row per designated INN, with columns `wave` (OpenSanctions first-seen period), `intensity`, `n_western_lists`, and `fs_year`.

The KSE database is updated continuously, so a fresh download can differ slightly from the 5 December 2026 snapshot used in the paper. Table 10's RFSD-based measures (rows 1–2 and Panels B–C) do not depend on KSE.

## Code (run in this order)

| Script | What it does | Produces |
|---|---|---|
| `00_download_rfsd.py` | Downloads RFSD 2014–2025 | `data/rfsd/` |
| `00_download_kse.py` | Downloads the KSE company lists | `data/kse/raw/` |
| `01_parse_kse.py` | Parses KSE pages into one table | `data/kse/kse_leave_russia.csv` |
| `02_build_panel.py` | Rebuilds the CEM-matched panel (OKVED section × 2021 asset decile; up to 30 controls per treated firm per stratum) | `data/derived/panel_rebuild.parquet`, `cem_rebuild.csv` |
| `03_replicate_baseline.py` | Checks the rebuilt panel against the paper's baseline (Section 4.5, ¶2) | `03_baseline_replication.csv`, `03_event_study_rebuild.csv` |
| `04_mechanism_ddd.py` | Sector exposure measures and Sanctioned × Post × Exposure (Table 10, Panel A) | `04_sector_exposure.csv`, `04_mechanism_ddd.csv` |
| `05_mechanism_checks.py` | Time-varying vacated share and domestic spillovers (Table 10, Panels B–C) | `05_mechanism_checks.csv`, `05_vacated_by_division_year.csv` |
| `06_selection.py` | Propensity-score matching, entropy balancing, balance and overlap (Table 2, Figure 2). Run again with `EXCL_REV=1` for the variant without 2021 revenue | `06_balance_smd*.csv`, `06_selection_did*.csv`, `06_event_study_*.csv` |
| `07_alt_did.py` | Callaway–Sant'Anna doubly robust, outcome-regression and IPW estimators (Table 4) | `07_csdid_overall.csv`, `07_csdid_dynamic.csv` |
| `08_figures.py` | Figures 2 and 6 | `output/figures/fig2_*.pdf/png`, `fig6_*.pdf/png` |

Tables are written to `output/tables/`, figures to `output/figures/`. The committed outputs are the ones reported in the paper.

## Mapping to the paper

| Paper | Output file(s) |
|---|---|
| Section 4.5, rebuilt baseline (0.244, quadratic 0.174) | `03_baseline_replication.csv` |
| Table 2, Panel A | `06_balance_smd.csv` (`06_balance_smd_norev.csv` for the variant) |
| Table 2, Panel B | `06_selection_did.csv`, `06_selection_did_norev.csv` |
| Table 4 | `07_csdid_overall.csv`, `07_csdid_dynamic.csv` |
| Table 10, Panel A | `04_mechanism_ddd.csv` (linear-trend and no-trend rows; firm- and division-clustered SEs) |
| Table 10, Panels B–C | `05_mechanism_checks.csv` |
| Figure 6 | `fig6_event_study_estimators.pdf` (from `03_event_study_rebuild.csv`, `06_event_study_*.csv`, `07_csdid_dynamic.csv`) |
| Figure 2 | `fig2_overlap.pdf` |

## Notes on reproducibility

- **Randomness.** All sampling is deterministic: control draws use DuckDB `HASH(inn || seed)` with fixed seeds (`jce2026`, `pool`, `csdid`, `spill`), and NumPy uses `default_rng(2026)`. Bootstrap standard errors in `07_alt_did.py` (999 multiplier draws) can vary in the third decimal between runs.
- **Rebuilt panel versus the original.** The original 30:1 control draw was not seeded, and the RFSD release has been revised since February 2026. The rebuilt panel therefore differs slightly from the paper's original panel (1,923 vs 1,982 treated firms in the revenue sample; baseline 0.244 vs 0.260), as stated in Section 4.5.
- **Units.** RFSD money values are in thousand roubles. KSE revenue is in USD million and is converted at the 2021 average rate of 73.65 RUB/USD.
- **Foreign ownership** uses the OKFS codes 22, 23, 27 and 31–35 recorded in RFSD.
- **Memory.** Heavy steps run in DuckDB with a 4 GB memory limit; 16 GB of RAM is sufficient.
