#!/usr/bin/env python3
"""
Phase 6 Fix: Coefficient Reconciliation
========================================
Diagnoses and fixes the coefficient mismatch between:
  - rfsd_fixes_v3.py (Phase 5): 2022: +0.144, 2023: +0.332, 2024: +0.243
  - phase6_robustness.py (Phase 6): 2022: +0.302, 2023: +0.613, 2024: +0.581

Root cause: Both scripts subsample 200K controls but with different selection:
  - Phase 5: ORDER BY inn (alphabetical → geographic bias)
  - Phase 6: ORDER BY HASH(inn) (pseudo-random, better but still breaks CEM)

Fix: Use ALL CEM-matched controls. Then rerun all Phase 6 robustness checks.
"""

import os, sys, time, gc, re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "rfsd_recon_output")
DATA = os.path.join(BASE, "rfsd_data", "RFSD")
PARQUET_GLOB = os.path.join(DATA, "year=*/part-0.parquet")
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)

def log(msg=""):
    print(msg, flush=True)

def mem_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        return -1

def extract_pyfixest_coefs(fit, ref_year=2021):
    coefs = fit.coef()
    ses = fit.se()
    pvals = fit.pvalue()
    result = {}
    for idx in coefs.index:
        bracket_years = re.findall(r'\[(\d{4})\]', str(idx))
        if bracket_years:
            yr = int(bracket_years[0])
            if yr != ref_year:
                result[yr] = {"coef": coefs[idx], "se": ses[idx],
                              "pval": pvals[idx], "term": str(idx)}
    result[ref_year] = {"coef": 0.0, "se": 0.0, "pval": np.nan, "term": "(ref)"}
    return result

def print_coefs(parsed, label=""):
    if label:
        log(f"\n  {label}:")
    log(f"  {'Year':>6}  {'Coef':>10}  {'SE':>10}  {'p-value':>10}  {'Sig':>4}")
    log(f"  {'----':>6}  {'----':>10}  {'----':>10}  {'-------':>10}  {'---':>4}")
    for yr in sorted(parsed.keys()):
        v = parsed[yr]
        sig = "***" if v["pval"] < 0.001 else ("**" if v["pval"] < 0.01 else ("*" if v["pval"] < 0.05 else ("+" if v["pval"] < 0.1 else "")))
        log(f"  {yr:>6}  {v['coef']:>10.4f}  {v['se']:>10.4f}  {v['pval']:>10.4f}  {sig:>4}")


# =============================================================================
# STAGE 0: DIAGNOSTIC — Reproduce & Compare All Three Specifications
# =============================================================================
def stage0_diagnostic():
    log("\n" + "=" * 70)
    log("STAGE 0: DIAGNOSTIC — Coefficient Reconciliation")
    log("=" * 70)

    import duckdb, pyfixest as pf
    t0 = time.time()

    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")
    con = duckdb.connect()

    # Build full CEM panel in DuckDB
    log("  Building full CEM panel...")
    con.execute(f"""
        CREATE TABLE panel AS
        SELECT
            r.inn,
            r.year,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0
                 AND CAST(r.filed AS BOOLEAN)
                 THEN LN(CAST(r.line_2110 AS DOUBLE)) END AS log_revenue,
            cem.cem_weight,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            CASE WHEN cem.sanctions_tier = 'ukraine_only' THEN 1 ELSE 0 END AS ukraine_only,
            LEFT(r.okved, 2) AS okved2,
            r.okved_section
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
    """)

    n_total = con.execute("SELECT COUNT(*) FROM panel").fetchone()[0]
    n_firms = con.execute("SELECT COUNT(DISTINCT inn) FROM panel").fetchone()[0]
    n_western = con.execute("SELECT COUNT(DISTINCT inn) FROM panel WHERE western=1").fetchone()[0]
    n_control = con.execute("SELECT COUNT(DISTINCT inn) FROM panel WHERE western=0 AND ukraine_only=0").fetchone()[0]
    log(f"  Full panel: {n_total:,} rows, {n_firms:,} firms")
    log(f"  Western: {n_western}, Controls: {n_control}")
    log(f"  Memory: {mem_mb():.0f} MB")

    # ── Test A: Phase 5 sampling (ORDER BY inn, includes Ukraine) ──
    log("\n  Test A: Phase 5 sampling (ORDER BY inn, includes Ukraine-only)...")
    df_a = con.execute("""
        SELECT inn, year, log_revenue, western, ukraine_only, cem_weight
        FROM panel
        WHERE log_revenue IS NOT NULL
          AND (western = 1 OR ukraine_only = 1
               OR inn IN (
                   SELECT inn FROM panel
                   WHERE western = 0 AND ukraine_only = 0
                   QUALIFY ROW_NUMBER() OVER (PARTITION BY year ORDER BY inn) <= 200000
               ))
    """).fetchdf()
    df_a["inn_id"] = df_a["inn"].astype("category").cat.codes
    df_a["year_int"] = df_a["year"].astype(int)
    n_ctrl_a = df_a[(df_a.western == 0) & (df_a.ukraine_only == 0)].inn.nunique()
    log(f"  Sample A: {len(df_a):,} rows, {df_a.inn.nunique():,} firms, {n_ctrl_a:,} pure controls")

    fit_a = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df_a, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_a = extract_pyfixest_coefs(fit_a, ref_year=2021)
    print_coefs(parsed_a, "Test A (Phase 5 spec: ORDER BY inn + Ukraine)")
    del df_a; gc.collect()

    # ── Test B: Phase 6 sampling (ORDER BY HASH, excludes Ukraine) ──
    log("\n  Test B: Phase 6 sampling (ORDER BY HASH, excludes Ukraine-only)...")
    df_b = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL
            ORDER BY HASH(inn) LIMIT 200000
        )
        SELECT inn, year, log_revenue, western, cem_weight
        FROM panel
        WHERE log_revenue IS NOT NULL
          AND (western = 1 OR inn IN (SELECT inn FROM control_firms))
    """).fetchdf()
    df_b["inn_id"] = df_b["inn"].astype("category").cat.codes
    df_b["year_int"] = df_b["year"].astype(int)
    n_ctrl_b = df_b[df_b.western == 0].inn.nunique()
    log(f"  Sample B: {len(df_b):,} rows, {df_b.inn.nunique():,} firms, {n_ctrl_b:,} controls")

    fit_b = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df_b, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_b = extract_pyfixest_coefs(fit_b, ref_year=2021)
    print_coefs(parsed_b, "Test B (Phase 6 spec: HASH sample, no Ukraine)")
    del df_b; gc.collect()

    # ── Test C: FULL CEM panel (no subsampling, excludes Ukraine) ──
    log("\n  Test C: FULL CEM panel (no subsampling, excludes Ukraine-only)...")
    df_c = con.execute("""
        SELECT inn, year, log_revenue, western, cem_weight
        FROM panel
        WHERE log_revenue IS NOT NULL
          AND ukraine_only = 0
    """).fetchdf()
    df_c["inn_id"] = df_c["inn"].astype("category").cat.codes
    df_c["year_int"] = df_c["year"].astype(int)
    n_ctrl_c = df_c[df_c.western == 0].inn.nunique()
    log(f"  Sample C: {len(df_c):,} rows, {df_c.inn.nunique():,} firms, {n_ctrl_c:,} controls")
    log(f"  Memory before regression: {mem_mb():.0f} MB")

    fit_c = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df_c, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_c = extract_pyfixest_coefs(fit_c, ref_year=2021)
    print_coefs(parsed_c, "Test C (FULL panel, no subsample, no Ukraine)")
    del df_c; gc.collect()

    # ── Test D: FULL CEM panel (no subsampling, includes Ukraine) ──
    log("\n  Test D: FULL CEM panel (no subsampling, includes Ukraine-only)...")
    df_d = con.execute("""
        SELECT inn, year, log_revenue, western, cem_weight
        FROM panel
        WHERE log_revenue IS NOT NULL
    """).fetchdf()
    df_d["inn_id"] = df_d["inn"].astype("category").cat.codes
    df_d["year_int"] = df_d["year"].astype(int)
    n_ctrl_d = df_d[df_d.western == 0].inn.nunique()
    log(f"  Sample D: {len(df_d):,} rows, {df_d.inn.nunique():,} firms, {n_ctrl_d:,} controls+ukraine")
    log(f"  Memory before regression: {mem_mb():.0f} MB")

    fit_d = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df_d, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_d = extract_pyfixest_coefs(fit_d, ref_year=2021)
    print_coefs(parsed_d, "Test D (FULL panel, no subsample, WITH Ukraine)")
    del df_d; gc.collect()

    # ── Summary comparison ──
    log("\n" + "=" * 70)
    log("COMPARISON: Post-2022 Intensive Margin Coefficients")
    log("=" * 70)
    log(f"\n  {'Year':>6}  {'A (P5 spec)':>12}  {'B (P6 spec)':>12}  {'C (Full-noU)':>13}  {'D (Full+U)':>12}")
    log(f"  {'----':>6}  {'-----------':>12}  {'-----------':>12}  {'------------':>13}  {'----------':>12}")
    for yr in [2018, 2019, 2020, 2021, 2022, 2023, 2024]:
        ca = parsed_a.get(yr, {}).get("coef", 0)
        cb = parsed_b.get(yr, {}).get("coef", 0)
        cc = parsed_c.get(yr, {}).get("coef", 0)
        cd = parsed_d.get(yr, {}).get("coef", 0)
        log(f"  {yr:>6}  {ca:>12.4f}  {cb:>12.4f}  {cc:>13.4f}  {cd:>12.4f}")

    log(f"\n  Reference from result1_v2_intensive.csv (did_intensive_clustered):")
    log(f"  2022: 0.1445, 2023: 0.3318, 2024: 0.2433")
    log(f"\n  Reference from within_industry_test.csv (baseline_coef):")
    log(f"  2022: 0.3021, 2023: 0.6134, 2024: 0.5812")

    con.close()
    log(f"\n  Diagnostic done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    gc.collect()

    # Return the "correct" specification (full panel, no subsample)
    return parsed_c


# =============================================================================
# STAGE 1: Rerun Within-Industry Test with Full Panel
# =============================================================================
def stage1_within_industry_full(parsed_baseline):
    log("\n" + "=" * 70)
    log("STAGE 1: Within-Industry Test — FULL CEM Panel")
    log("=" * 70)

    import duckdb, pyfixest as pf
    t0 = time.time()

    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")
    con = duckdb.connect()

    log("  Loading full panel with OKVED2...")
    df = con.execute(f"""
        SELECT
            r.inn,
            r.year,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0
                 AND CAST(r.filed AS BOOLEAN)
                 THEN LN(CAST(r.line_2110 AS DOUBLE)) END AS log_revenue,
            cem.cem_weight,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            CASE WHEN cem.sanctions_tier = 'ukraine_only' THEN 1 ELSE 0 END AS ukraine_only,
            LEFT(r.okved, 2) AS okved2
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
          AND CAST(r.line_2110 AS DOUBLE) > 0
          AND CAST(r.filed AS BOOLEAN)
          AND cem.sanctions_tier != 'ukraine_only'
    """).fetchdf()
    con.close()

    df["inn_id"] = df["inn"].astype("category").cat.codes
    df["year_int"] = df["year"].astype(int)
    df["okved2_year"] = df["okved2"] + "_" + df["year"].astype(str)
    df["okved2_year_id"] = df["okved2_year"].astype("category").cat.codes

    log(f"  Sample: {len(df):,} rows, {df.inn.nunique():,} firms")
    log(f"  Western: {df[df.western==1].inn.nunique()} firms")
    log(f"  Unique OKVED2: {df.okved2.nunique()}, OKVED2×year cells: {df.okved2_year.nunique()}")
    log(f"  Memory: {mem_mb():.0f} MB")

    # 1A: Baseline — firm + year FE only
    log(f"\n  1A: Baseline (firm + year FE):")
    fit_base = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_base = extract_pyfixest_coefs(fit_base, ref_year=2021)
    print_coefs(parsed_base, "Baseline: firm + year FE (FULL panel)")

    # Verify this matches diagnostic Test C
    log(f"\n  Verification against diagnostic:")
    for yr in [2022, 2023, 2024]:
        diag = parsed_baseline.get(yr, {}).get("coef", 0)
        here = parsed_base.get(yr, {}).get("coef", 0)
        match = "MATCH" if abs(diag - here) < 0.01 else "MISMATCH!"
        log(f"    {yr}: diag={diag:.4f}, here={here:.4f} → {match}")

    # 1B: With 2-digit OKVED × year FE
    # NOTE: year FE is nested within OKVED2×year FE, so we can use 2-way FE
    # (inn + okved2_year) instead of 3-way FE (inn + year + okved2_year).
    # 2-way FE converges much faster in pyfixest's alternating projections.
    log(f"\n  1B: With OKVED2 × year FE (2-way: inn + okved2×year):")
    fit_okved2 = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + okved2_year_id",
        data=df, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_okved2 = extract_pyfixest_coefs(fit_okved2, ref_year=2021)
    print_coefs(parsed_okved2, "With OKVED2 × year FE (FULL panel)")

    # Comparison
    log(f"\n  Post-2022 comparison:")
    log(f"  {'Year':>6}  {'Baseline':>10}  {'OKVED2×Yr':>10}  {'Attenuation':>12}")
    for yr in [2022, 2023, 2024]:
        b = parsed_base.get(yr, {}).get("coef", 0)
        o = parsed_okved2.get(yr, {}).get("coef", 0)
        att = ((o - b) / abs(b) * 100) if abs(b) > 0.001 else 0
        log(f"  {yr:>6}  {b:>10.4f}  {o:>10.4f}  {att:>11.1f}%")

    # Save corrected results
    rows = []
    for yr in sorted(parsed_base.keys()):
        row = {"year": yr}
        vb = parsed_base[yr]
        row["baseline_coef"] = vb["coef"]
        row["baseline_se"] = vb["se"]
        row["baseline_pval"] = vb["pval"]
        vo = parsed_okved2.get(yr, {})
        row["okved2yr_coef"] = vo.get("coef", np.nan)
        row["okved2yr_se"] = vo.get("se", np.nan)
        row["okved2yr_pval"] = vo.get("pval", np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "within_industry_test_v2.csv"), index=False)
    log(f"  Saved: within_industry_test_v2.csv")

    del df; gc.collect()
    log(f"\n  Stage 1 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return parsed_base, parsed_okved2


# =============================================================================
# STAGE 2: Rerun Size-Interaction Test with Full Panel
# =============================================================================
def stage2_size_interaction_full():
    log("\n" + "=" * 70)
    log("STAGE 2: Size-Interaction Test — FULL CEM Panel")
    log("=" * 70)

    import duckdb, pyfixest as pf
    t0 = time.time()

    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")
    con = duckdb.connect()

    log("  Loading full panel with 2021 revenue quartile...")
    con.execute(f"""
        CREATE TABLE panel AS
        SELECT
            r.inn,
            r.year,
            CAST(r.line_2110 AS DOUBLE) AS revenue,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0
                 AND CAST(r.filed AS BOOLEAN)
                 THEN LN(CAST(r.line_2110 AS DOUBLE)) END AS log_revenue,
            cem.cem_weight,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            CASE WHEN cem.sanctions_tier = 'ukraine_only' THEN 1 ELSE 0 END AS ukraine_only
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
    """)

    # Revenue quartile from 2021 (exclude ukraine_only to avoid shifting thresholds)
    con.execute("""
        CREATE TABLE firm_quartile AS
        SELECT inn,
               NTILE(4) OVER (ORDER BY revenue) AS rev_quartile
        FROM panel
        WHERE year = 2021 AND revenue IS NOT NULL AND revenue > 0
          AND ukraine_only = 0
    """)

    df = con.execute("""
        SELECT p.inn, p.year, p.log_revenue, p.western, p.cem_weight,
               fq.rev_quartile
        FROM panel p
        LEFT JOIN firm_quartile fq ON p.inn = fq.inn
        WHERE p.log_revenue IS NOT NULL
          AND p.ukraine_only = 0
          AND fq.rev_quartile IS NOT NULL
    """).fetchdf()
    con.close()

    df["inn_id"] = df["inn"].astype("category").cat.codes
    df["year_int"] = df["year"].astype(int)
    df["large"] = (df["rev_quartile"] == 4).astype(int)
    df["western_large"] = df["western"] * df["large"]

    treated = df[df.western == 1]
    log(f"\n  Sample: {len(df):,} rows, {df.inn.nunique():,} firms")
    log(f"  Western treated: {treated.inn.nunique()} firms")
    log(f"    Q1: {treated[treated.rev_quartile==1].inn.nunique()}")
    log(f"    Q2: {treated[treated.rev_quartile==2].inn.nunique()}")
    log(f"    Q3: {treated[treated.rev_quartile==3].inn.nunique()}")
    log(f"    Q4: {treated[treated.rev_quartile==4].inn.nunique()}")
    log(f"  Memory: {mem_mb():.0f} MB")

    # 2A: Pooled baseline
    log(f"\n  2A: Pooled baseline:")
    fit_pooled = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_pooled = extract_pyfixest_coefs(fit_pooled, ref_year=2021)
    print_coefs(parsed_pooled, "Pooled (all sizes, FULL panel)")

    # 2B: With size interaction (proper DDD: add large×year to control for size trends)
    df["large"] = (df["rev_quartile"] == 4).astype(int)
    df["western_large"] = df["western"] * df["large"]
    log(f"\n  2B: Size interaction (DDD: base + large×year + western×large×year):")
    fit_size = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) + "
        "i(year_int, western_large, ref=2021) + "
        "i(year_int, large, ref=2021) | inn_id + year_int",
        data=df, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )

    coefs = fit_size.coef()
    ses = fit_size.se()
    pvals = fit_size.pvalue()

    parsed_base = {}
    parsed_large_delta = {}
    for idx in coefs.index:
        bracket_years = re.findall(r'\[(\d{4})\]', str(idx))
        if not bracket_years:
            continue
        yr = int(bracket_years[0])
        if yr == 2021:
            continue
        if "western_large" in str(idx):
            parsed_large_delta[yr] = {"coef": coefs[idx], "se": ses[idx], "pval": pvals[idx]}
        else:
            parsed_base[yr] = {"coef": coefs[idx], "se": ses[idx], "pval": pvals[idx]}

    log(f"\n  Size interaction results:")
    log(f"  {'Year':>6}  {'Q1-Q3 (base)':>13}  {'Q4 delta':>10}  {'Q4 total':>10}  {'base_p':>8}  {'delta_p':>8}")
    for yr in [2018, 2019, 2020, 2022, 2023, 2024]:
        b = parsed_base.get(yr, {}).get("coef", 0)
        bp = parsed_base.get(yr, {}).get("pval", 1)
        d = parsed_large_delta.get(yr, {}).get("coef", 0)
        dp = parsed_large_delta.get(yr, {}).get("pval", 1)
        log(f"  {yr:>6}  {b:>13.4f}  {d:>10.4f}  {b+d:>10.4f}  {bp:>8.4f}  {dp:>8.4f}")

    # 2C: Separate regressions for Q4 and Q1-Q3
    log(f"\n  2C: Separate Q4 regression:")
    df_q4 = df[df.rev_quartile == 4].copy()
    df_q4["inn_id"] = df_q4["inn"].astype("category").cat.codes
    fit_q4 = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df_q4, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_q4 = extract_pyfixest_coefs(fit_q4, ref_year=2021)
    print_coefs(parsed_q4, "Q4 only (large firms, FULL panel)")

    log(f"\n  2D: Separate Q1-Q3 regression:")
    df_q123 = df[df.rev_quartile <= 3].copy()
    df_q123["inn_id"] = df_q123["inn"].astype("category").cat.codes
    fit_q123 = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df_q123, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed_q123 = extract_pyfixest_coefs(fit_q123, ref_year=2021)
    print_coefs(parsed_q123, "Q1-Q3 only (small/medium firms, FULL panel)")

    # Save
    rows = []
    for yr in sorted(set(list(parsed_base.keys()) + [2021])):
        row = {"year": yr}
        if yr == 2021:
            row.update({"base_coef": 0, "base_se": 0, "base_pval": np.nan,
                        "large_delta_coef": 0, "large_delta_se": 0, "large_delta_pval": np.nan,
                        "q4_coef": 0, "q4_se": 0, "q1q3_coef": 0, "q1q3_se": 0})
        else:
            vb = parsed_base.get(yr, {})
            vd = parsed_large_delta.get(yr, {})
            vq4 = parsed_q4.get(yr, {})
            vq123 = parsed_q123.get(yr, {})
            row["base_coef"] = vb.get("coef", np.nan)
            row["base_se"] = vb.get("se", np.nan)
            row["base_pval"] = vb.get("pval", np.nan)
            row["large_delta_coef"] = vd.get("coef", np.nan)
            row["large_delta_se"] = vd.get("se", np.nan)
            row["large_delta_pval"] = vd.get("pval", np.nan)
            row["q4_coef"] = vq4.get("coef", np.nan)
            row["q4_se"] = vq4.get("se", np.nan)
            row["q1q3_coef"] = vq123.get("coef", np.nan)
            row["q1q3_se"] = vq123.get("se", np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "size_interaction_test_v2.csv"), index=False)
    log(f"  Saved: size_interaction_test_v2.csv")

    del df, df_q4, df_q123; gc.collect()
    log(f"\n  Stage 2 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return parsed_pooled, parsed_base, parsed_large_delta


# =============================================================================
# STAGE 3: Rerun Placebo with Full Panel
# =============================================================================
def stage3_placebo_full(n_iter=500):
    log("\n" + "=" * 70)
    log(f"STAGE 3: Placebo Test — FULL CEM Panel ({n_iter} iterations)")
    log("=" * 70)

    import duckdb, pyfixest as pf
    t0 = time.time()

    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")
    con = duckdb.connect()

    # Build panel
    log("  Building panel...")
    con.execute(f"""
        CREATE TABLE panel AS
        SELECT
            r.inn,
            r.year,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0
                 AND CAST(r.filed AS BOOLEAN)
                 THEN LN(CAST(r.line_2110 AS DOUBLE)) END AS log_revenue,
            cem.cem_weight,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            CASE WHEN cem.sanctions_tier = 'ukraine_only' THEN 1 ELSE 0 END AS ukraine_only,
            r.okved_section
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
    """)

    # Get treated sector distribution (modal sector per firm)
    sector_dist = con.execute("""
        WITH firm_sector AS (
            SELECT inn, okved_section, COUNT(*) AS n_years
            FROM panel WHERE western = 1 AND log_revenue IS NOT NULL
            GROUP BY inn, okved_section
        ),
        firm_modal_sector AS (
            SELECT inn, okved_section FROM (
                SELECT inn, okved_section,
                       ROW_NUMBER() OVER (PARTITION BY inn ORDER BY n_years DESC) AS rn
                FROM firm_sector
            ) sub WHERE rn = 1
        )
        SELECT okved_section, COUNT(DISTINCT inn) AS n_treated
        FROM firm_modal_sector GROUP BY okved_section ORDER BY n_treated DESC
    """).fetchdf()
    n_treated_total = sector_dist['n_treated'].sum()
    log(f"  Treated firms: {n_treated_total}")

    # For placebo: use 100K control subsample (full panel is too slow for 500 iterations)
    # But the REAL coefficient must be computed on FULL panel
    log(f"\n  Computing real pooled coefficient on FULL panel...")
    real_df = con.execute("""
        SELECT inn, year, log_revenue, western, cem_weight
        FROM panel
        WHERE log_revenue IS NOT NULL AND ukraine_only = 0
    """).fetchdf()
    real_df["inn_id"] = real_df["inn"].astype("category").cat.codes
    real_df["year_int"] = real_df["year"].astype(int)
    real_df["western_post"] = real_df["western"] * (real_df["year"] >= 2022).astype(int)

    fit_real = pf.feols(
        "log_revenue ~ western_post | inn_id + year_int",
        data=real_df, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    real_coef = fit_real.coef()["western_post"]
    real_se = fit_real.se()["western_post"]
    real_pval = fit_real.pvalue()["western_post"]
    log(f"  Real pooled coef (FULL panel): {real_coef:.4f} (SE={real_se:.4f}, p={real_pval:.4f})")
    del real_df; gc.collect()

    # Build placebo panel: 100K controls (speed vs accuracy tradeoff)
    # Use random subsample only for the 500 placebo iterations
    log(f"\n  Building control-only panel for placebo (100K firms)...")
    placebo_df = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0 AND log_revenue IS NOT NULL
            ORDER BY HASH(inn || 'placebo_v2') LIMIT 100000
        )
        SELECT p.inn, p.year, p.log_revenue, p.cem_weight, p.okved_section
        FROM panel p
        INNER JOIN control_firms cf ON p.inn = cf.inn
        WHERE p.log_revenue IS NOT NULL
    """).fetchdf()
    con.close()

    log(f"  Placebo panel: {len(placebo_df):,} rows, {placebo_df.inn.nunique():,} firms")

    # Prep
    firm_sectors = placebo_df.groupby("inn")["okved_section"].first().reset_index()
    sector_to_firms = {}
    for sector in firm_sectors["okved_section"].unique():
        sector_to_firms[sector] = firm_sectors[firm_sectors.okved_section == sector]["inn"].values
    sector_target = dict(zip(sector_dist["okved_section"], sector_dist["n_treated"]))

    placebo_df["inn_id"] = placebo_df["inn"].astype("category").cat.codes
    placebo_df["year_int"] = placebo_df["year"].astype(int)
    post_mask = (placebo_df["year"] >= 2022).astype(int).values

    # Run iterations
    log(f"\n  Running {n_iter} placebo iterations...")
    placebo_coefs = []
    rng = np.random.default_rng(seed=42)
    t_iter = time.time()

    for i in range(n_iter):
        placebo_treated = set()
        for sector, n_needed in sector_target.items():
            available = sector_to_firms.get(sector, np.array([]))
            if len(available) == 0:
                continue
            n_sample = min(n_needed, len(available))
            sampled = rng.choice(available, size=n_sample, replace=False)
            placebo_treated.update(sampled)

        placebo_df["placebo_western"] = placebo_df["inn"].isin(placebo_treated).astype(int)
        placebo_df["placebo_post"] = placebo_df["placebo_western"].values * post_mask

        try:
            fit_p = pf.feols(
                "log_revenue ~ placebo_post | inn_id + year_int",
                data=placebo_df, weights="cem_weight", vcov={"CRV1": "inn_id"}
            )
            placebo_coefs.append(fit_p.coef()["placebo_post"])
        except Exception:
            continue

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t_iter
            rate = (i + 1) / elapsed
            remaining = (n_iter - i - 1) / rate
            log(f"    {i+1}/{n_iter} ({elapsed:.0f}s, ~{remaining:.0f}s remaining)")

    placebo_coefs = np.array(placebo_coefs)
    log(f"\n  {len(placebo_coefs)} valid iterations in {time.time()-t_iter:.1f}s")
    if len(placebo_coefs) < 0.9 * n_iter:
        log(f"  WARNING: Only {len(placebo_coefs)}/{n_iter} iterations succeeded!")

    # Two-sided p-value (more conservative, standard for randomization inference)
    empirical_p = np.mean(np.abs(placebo_coefs) >= np.abs(real_coef))
    log(f"\n  Placebo distribution:")
    log(f"    Mean:   {placebo_coefs.mean():.4f}")
    log(f"    Std:    {placebo_coefs.std():.4f}")
    log(f"    95th:   {np.percentile(placebo_coefs, 95):.4f}")
    log(f"  Real coef (FULL panel): {real_coef:.4f}")
    log(f"  Empirical p: {empirical_p:.4f}")
    log(f"  RESULT: {'PASS' if empirical_p < 0.05 else 'FAIL'}")

    # Save
    pd.DataFrame({"placebo_coef": placebo_coefs}).to_csv(
        os.path.join(OUT, "placebo_coefficients_v2.csv"), index=False)
    pd.DataFrame([{
        "real_coef": real_coef, "real_se": real_se, "real_pval": real_pval,
        "placebo_mean": placebo_coefs.mean(), "placebo_std": placebo_coefs.std(),
        "placebo_p5": np.percentile(placebo_coefs, 5),
        "placebo_p95": np.percentile(placebo_coefs, 95),
        "empirical_p": empirical_p, "n_iterations": len(placebo_coefs),
        "note": "real_coef from FULL CEM panel; placebo on 100K subsample"
    }]).to_csv(os.path.join(OUT, "placebo_summary_v2.csv"), index=False)

    # Plot
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(placebo_coefs, bins=50, color="steelblue", alpha=0.7, edgecolor="white",
                label=f"Placebo (n={len(placebo_coefs)})")
        ax.axvline(real_coef, color="red", linewidth=2, linestyle="--",
                   label=f"Real (full panel): {real_coef:.4f}")
        ax.axvline(np.percentile(placebo_coefs, 95), color="orange", linewidth=1,
                   linestyle=":", label=f"95th pctl: {np.percentile(placebo_coefs, 95):.4f}")
        ax.set_xlabel("Pooled DiD Coefficient (western × post)")
        ax.set_ylabel("Frequency")
        ax.set_title(f"Placebo Test (corrected, {n_iter} iterations)\nEmpirical p = {empirical_p:.4f}")
        ax.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(OUT, "figures", "placebo_histogram_v2.png"), dpi=150)
        fig.savefig(os.path.join(OUT, "figures", "placebo_histogram_v2.pdf"))
        plt.close(fig)
        log(f"  Histogram saved")
    except Exception as e:
        log(f"  Plot failed: {e}")

    del placebo_df; gc.collect()
    log(f"\n  Stage 3 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return {"real_coef": real_coef, "empirical_p": empirical_p}


# =============================================================================
# STAGE 4: Rerun Profitability with Full Panel
# =============================================================================
def stage4_profitability_full():
    log("\n" + "=" * 70)
    log("STAGE 4: Cash & Profitability — FULL CEM Panel")
    log("=" * 70)

    import duckdb, pyfixest as pf
    t0 = time.time()

    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")
    con = duckdb.connect()

    log("  Loading full panel with financial variables...")
    df = con.execute(f"""
        SELECT
            r.inn,
            r.year,
            CAST(r.line_2110 AS DOUBLE) AS revenue,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0 AND CAST(r.filed AS BOOLEAN)
                 THEN LN(CAST(r.line_2110 AS DOUBLE)) END AS log_revenue,
            cem.cem_weight,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            CASE WHEN cem.sanctions_tier = 'ukraine_only' THEN 1 ELSE 0 END AS ukraine_only,
            -- Financial ratios (compute here to avoid large intermediate tables)
            CASE WHEN CAST(r.line_1600 AS DOUBLE) > 0 AND CAST(r.line_2400 AS DOUBLE) IS NOT NULL
                 THEN CAST(r.line_2400 AS DOUBLE) / CAST(r.line_1600 AS DOUBLE) END AS roa,
            CASE WHEN CAST(r.line_1600 AS DOUBLE) > 0 AND CAST(r.line_1250 AS DOUBLE) IS NOT NULL
                 THEN CAST(r.line_1250 AS DOUBLE) / CAST(r.line_1600 AS DOUBLE) END AS cash_ratio,
            CASE WHEN CAST(r.line_1600 AS DOUBLE) > 0
                 THEN (COALESCE(CAST(r.line_1400 AS DOUBLE), 0) +
                       COALESCE(CAST(r.line_1500 AS DOUBLE), 0)) /
                      CAST(r.line_1600 AS DOUBLE) END AS leverage,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0 AND CAST(r.line_2120 AS DOUBLE) IS NOT NULL
                 THEN (CAST(r.line_2110 AS DOUBLE) - ABS(CAST(r.line_2120 AS DOUBLE))) /
                      CAST(r.line_2110 AS DOUBLE) END AS gross_margin
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
          AND cem.sanctions_tier != 'ukraine_only'
          AND CAST(r.filed AS BOOLEAN)
    """).fetchdf()
    con.close()

    df["inn_id"] = df["inn"].astype("category").cat.codes
    df["year_int"] = df["year"].astype(int)
    log(f"  Sample: {len(df):,} rows, {df.inn.nunique():,} firms")
    log(f"  Memory: {mem_mb():.0f} MB")

    # Winsorize extreme ratios
    for col in ["roa", "cash_ratio", "leverage", "gross_margin"]:
        valid = df[col].dropna()
        if len(valid) > 0:
            lo, hi = valid.quantile(0.01), valid.quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    results = {}
    for outcome, label in [("roa", "ROA (net income/assets)"),
                           ("cash_ratio", "Cash/Assets"),
                           ("leverage", "Leverage (debt/assets)"),
                           ("gross_margin", "Gross margin")]:
        subset = df[df[outcome].notna()].copy()
        if len(subset) < 1000:
            log(f"\n  {label}: too few observations ({len(subset)}), skipping")
            continue

        subset["inn_id"] = subset["inn"].astype("category").cat.codes
        log(f"\n  {label}: {len(subset):,} rows, {subset.inn.nunique():,} firms")

        try:
            fit = pf.feols(
                f"{outcome} ~ i(year_int, western, ref=2021) | inn_id + year_int",
                data=subset, weights="cem_weight", vcov={"CRV1": "inn_id"}
            )
            parsed = extract_pyfixest_coefs(fit, ref_year=2021)
            print_coefs(parsed, label)
            results[outcome] = parsed
        except Exception as e:
            log(f"  ERROR: {e}")

    # Save
    rows = []
    for yr in range(2018, 2025):
        row = {"year": yr}
        for outcome in ["roa", "cash_ratio", "leverage", "gross_margin"]:
            p = results.get(outcome, {}).get(yr, {})
            row[f"{outcome}_coef"] = p.get("coef", np.nan)
            row[f"{outcome}_se"] = p.get("se", np.nan)
            row[f"{outcome}_pval"] = p.get("pval", np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "profitability_results_v2.csv"), index=False)
    log(f"\n  Saved: profitability_results_v2.csv")

    del df; gc.collect()
    log(f"\n  Stage 4 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return results


# =============================================================================
# STAGE 5: Update Main Intensive Margin Results
# =============================================================================
def stage5_update_main_results():
    log("\n" + "=" * 70)
    log("STAGE 5: Update Main Intensive Margin (FULL panel, no subsample)")
    log("=" * 70)

    import duckdb, pyfixest as pf
    t0 = time.time()

    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")
    con = duckdb.connect()

    df = con.execute(f"""
        SELECT
            r.inn,
            r.year,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0
                 AND CAST(r.filed AS BOOLEAN)
                 THEN LN(CAST(r.line_2110 AS DOUBLE)) END AS log_revenue,
            cem.cem_weight,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            CASE WHEN cem.sanctions_tier = 'ukraine_only' THEN 1 ELSE 0 END AS ukraine_only
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
          AND CAST(r.line_2110 AS DOUBLE) > 0
          AND CAST(r.filed AS BOOLEAN)
          AND cem.sanctions_tier != 'ukraine_only'
    """).fetchdf()
    con.close()

    df["inn_id"] = df["inn"].astype("category").cat.codes
    df["year_int"] = df["year"].astype(int)
    log(f"  Sample: {len(df):,} rows, {df.inn.nunique():,} firms")
    log(f"  Western: {df[df.western==1].inn.nunique()}")
    log(f"  Controls: {df[df.western==0].inn.nunique()}")

    # Event study
    fit = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df, weights="cem_weight", vcov={"CRV1": "inn_id"}
    )
    parsed = extract_pyfixest_coefs(fit, ref_year=2021)
    print_coefs(parsed, "Main intensive margin (FULL panel, corrected)")

    # Percentage effects
    log(f"\n  Percentage effects (exp(β) - 1):")
    for yr in [2022, 2023, 2024]:
        c = parsed[yr]["coef"]
        pct = (np.exp(c) - 1) * 100
        log(f"    {yr}: β={c:.4f} → {pct:+.1f}%")

    # Save corrected results
    rows = []
    for yr in sorted(parsed.keys()):
        v = parsed[yr]
        rows.append({
            "year": yr,
            "coef": v["coef"],
            "se": v["se"],
            "pval": v["pval"],
            "pct_effect": (np.exp(v["coef"]) - 1) * 100 if yr != 2021 else 0
        })
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "result1_v3_intensive_corrected.csv"), index=False)
    log(f"  Saved: result1_v3_intensive_corrected.csv")

    del df; gc.collect()
    log(f"\n  Stage 5 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return parsed


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    log("=" * 70)
    log("PHASE 6 FIX: Coefficient Reconciliation & Corrected Robustness")
    log("=" * 70)
    log(f"Memory at start: {mem_mb():.0f} MB")

    t_total = time.time()

    # Stage 0: Diagnostic — already completed, use cached results
    # Test C (FULL panel, no subsample, no Ukraine) is the correct baseline:
    #   2018: 0.2717, 2019: 0.1944, 2020: 0.1668, 2022: 0.3026, 2023: 0.5950, 2024: 0.5655
    SKIP_DIAGNOSTIC = "--full" not in sys.argv
    if SKIP_DIAGNOSTIC:
        log("  Skipping Stage 0 diagnostic (already completed). Use --full to rerun.")
        parsed_baseline = {
            2018: {"coef": 0.2717, "se": 0.0453, "pval": 0.0, "term": "cached"},
            2019: {"coef": 0.1944, "se": 0.0423, "pval": 0.0, "term": "cached"},
            2020: {"coef": 0.1668, "se": 0.0349, "pval": 0.0, "term": "cached"},
            2021: {"coef": 0.0, "se": 0.0, "pval": np.nan, "term": "(ref)"},
            2022: {"coef": 0.3026, "se": 0.0347, "pval": 0.0, "term": "cached"},
            2023: {"coef": 0.5950, "se": 0.0452, "pval": 0.0, "term": "cached"},
            2024: {"coef": 0.5655, "se": 0.0514, "pval": 0.0, "term": "cached"},
        }
    else:
        parsed_baseline = stage0_diagnostic()
        gc.collect()

    # Stage 1: Within-industry with full panel
    parsed_base, parsed_okved2 = stage1_within_industry_full(parsed_baseline)
    gc.collect()

    # Stage 2: Size interaction with full panel
    parsed_pooled, parsed_size_base, parsed_size_delta = stage2_size_interaction_full()
    gc.collect()

    # Stage 3: Placebo with corrected real coefficient
    placebo_result = stage3_placebo_full(n_iter=500)
    gc.collect()

    # Stage 4: Profitability with full panel
    profit_results = stage4_profitability_full()
    gc.collect()

    # Stage 5: Update main result
    main_result = stage5_update_main_results()
    gc.collect()

    # ── Final Summary ──
    log("\n" + "=" * 70)
    log("FINAL SUMMARY: Corrected Coefficients")
    log("=" * 70)

    log(f"\n  Main intensive margin (log revenue, FULL CEM panel):")
    for yr in [2018, 2019, 2020, 2022, 2023, 2024]:
        v = main_result.get(yr, {})
        pct = (np.exp(v.get("coef", 0)) - 1) * 100
        log(f"    {yr}: β={v.get('coef',0):.4f} (SE={v.get('se',0):.4f}) → {pct:+.1f}%")

    log(f"\n  Within-industry test (OKVED2 × year FE attenuation):")
    for yr in [2022, 2023, 2024]:
        b = parsed_base.get(yr, {}).get("coef", 0)
        o = parsed_okved2.get(yr, {}).get("coef", 0)
        att = ((o - b) / abs(b) * 100) if abs(b) > 0.001 else 0
        log(f"    {yr}: baseline={b:.4f}, OKVED2×yr={o:.4f} ({att:+.1f}%)")

    log(f"\n  Placebo test:")
    log(f"    Real coef (FULL): {placebo_result['real_coef']:.4f}")
    log(f"    Empirical p: {placebo_result['empirical_p']:.4f}")
    log(f"    Result: {'PASS' if placebo_result['empirical_p'] < 0.05 else 'FAIL'}")

    log(f"\n  Total runtime: {time.time()-t_total:.1f}s")
    log(f"  Memory: {mem_mb():.0f} MB")
