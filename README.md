# Replication materials: Economic Sanctions, Firm Performance, and Selective Opacity

Replication code and results for

> Mergaliyeva, L., & Mergaliyev, S. *Economic Sanctions, Firm Performance, and Selective Opacity: Evidence from Russia after 2022.* Submitted to the *Journal of Comparative Economics*.

The paper matches near-universe Russian financial statements (RFSD, 2018–2024) to Western sanctions lists and compares designated firms with matched domestic controls in a difference-in-differences design.

## Contents

| Folder | What it reproduces |
|---|---|
| [`original_analysis/`](original_analysis) | The original analysis: sample construction, CEM matching, main revenue and filing estimates, event studies, robustness, sector heterogeneity, financial anatomy, and the original figures and tables (`paper_outputs/`) |
| [`JCE_replication/`](JCE_replication) | Analyses added in the revision: selection into designation (Table 2, Figure 2), Callaway–Sant'Anna estimators (Table 4, Figure 6), and the direct test of competitive reallocation (Table 10). Start with its [README](JCE_replication/README.md) |

## Data

| Data | Source |
|---|---|
| Russian Financial Statements Database (RFSD) | Bondarkov, Ledenev and Skougarevskiy (2025); https://huggingface.co/datasets/irlspbru/RFSD (DOI 10.57967/hf/4574) |
| Western sanctions designations | OpenSanctions, https://opensanctions.org; the designated INNs used in the paper are in `JCE_replication/data/sanctioned_inns.csv` |
| Foreign corporate exit from Russia | KSE Institute #LeaveRussia, https://leave-russia.org (snapshot of 5 December 2026 available from the authors on request) |

Raw data are not stored here: RFSD is about 6 GB and freely downloadable, and `JCE_replication/code/00_download_rfsd.py` fetches it.

## Running the revision analyses

```bash
cd JCE_replication
pip install -r requirements.txt
python run_all.py
```

The original-analysis scripts in `original_analysis/` expect the RFSD files in `original_analysis/rfsd_data/RFSD/year=YYYY/part-0.parquet`; the main pipeline is `rfsd_fixes_v3.py` followed by `phase5_analyses.py`, `phase6_robustness.py`, `phase6_fix_coefficients.py`, and `phase7_duckdb_native.py`.
