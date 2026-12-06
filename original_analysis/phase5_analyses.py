#!/usr/bin/env python3
"""
Phase 5: Additional Analyses for Reframed Sanctions Paper
==========================================================
Five analyses per CONTEXT_v7.md, all using pyfixest with
firm + year FE, firm-clustered SEs, CEM weights.

1. Formal extensive margin regression
2. Sector heterogeneity (extractive / manufacturing / services)
3. USD-denominated revenue (FX test)
4. Filing decomposition by firm size quartile
5. Ukraine dose-response on intensive margin

Uses existing CEM-matched panel from rfsd_fixes_v3.py outputs.
"""

import os, sys, time, gc, re, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "rfsd_recon_output")
DATA = os.path.join(BASE, "rfsd_data", "RFSD")
PARQUET_GLOB = os.path.join(DATA, "year=*/part-0.parquet")

# CBR annual average USD/RUB exchange rates
# Sources: Bank of Russia official statistics
USDRUB = {
    2018: 62.71,
    2019: 64.74,
    2020: 72.15,
    2021: 73.65,
    2022: 67.46,   # Dropped early 2022 due to capital controls, then recovered
    2023: 85.24,
    2024: 92.50,   # Approximate full-year average
}

def log(msg=""):
    print(msg, flush=True)

def mem_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        return -1

def extract_pyfixest_coefs(fit, ref_year=2021):
    """Robustly extract year-indexed coefficients from a pyfixest fit."""
    coefs = fit.coef()
    ses = fit.se()
    pvals = fit.pvalue()
    result = {}
    for idx in coefs.index:
        bracket_years = re.findall(r'\[(\d{4})\]', str(idx))
        if bracket_years:
            yr = int(bracket_years[0])
            if yr != ref_year:
                result[yr] = {
                    "coef": coefs[idx],
                    "se": ses[idx],
                    "pval": pvals[idx],
                    "term": str(idx),
                }
    result[ref_year] = {"coef": 0.0, "se": 0.0, "pval": np.nan, "term": "(ref)"}
    return result

def print_coefs(parsed, label=""):
    """Print extracted coefficients in a clean table."""
    if label:
        log(f"\n  {label}:")
    log(f"  {'Year':>6}  {'Coef':>10}  {'SE':>10}  {'p-value':>10}  {'Sig':>4}")
    log(f"  {'----':>6}  {'----':>10}  {'----':>10}  {'-------':>10}  {'---':>4}")
    for yr in sorted(parsed.keys()):
        v = parsed[yr]
        sig = "*" if v["pval"] < 0.05 else ("+" if v["pval"] < 0.1 else "")
        log(f"  {yr:>6}  {v['coef']:>10.4f}  {v['se']:>10.4f}  {v['pval']:>10.4f}  {sig:>4}")


# =============================================================================
# BUILD PANEL (shared across all analyses)
# =============================================================================
def build_panel():
    """Build CEM-matched panel in DuckDB, return connection."""
    import duckdb
    con = duckdb.connect()

    meta_path = os.path.join(OUT, "sanctioned_firms_metadata.csv")
    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")

    log("  Building CEM-matched panel...")
    t0 = time.time()

    con.execute(f"""
        CREATE TABLE panel AS
        SELECT
            r.inn,
            r.year,
            CAST(r.line_2110 AS DOUBLE) AS revenue,
            CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END AS filed,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0
                 AND CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END AS has_revenue,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0
                 AND CAST(r.filed AS BOOLEAN)
                 THEN LN(CAST(r.line_2110 AS DOUBLE)) END AS log_revenue,
            cem.sanctions_tier,
            cem.cem_weight,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            CASE WHEN cem.sanctions_tier = 'ukraine_only' THEN 1 ELSE 0 END AS ukraine_only,
            r.okved_section,
            r.region
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
    """)

    n = con.execute("SELECT COUNT(*) FROM panel").fetchone()[0]
    n_firms = con.execute("SELECT COUNT(DISTINCT inn) FROM panel").fetchone()[0]
    log(f"  Panel: {n:,} rows, {n_firms:,} firms. Built in {time.time()-t0:.1f}s")

    # Add 2021 revenue quartile for Analysis 4
    con.execute("""
        CREATE TABLE firm_quartile AS
        SELECT inn,
               NTILE(4) OVER (ORDER BY revenue) AS rev_quartile
        FROM panel
        WHERE year = 2021 AND revenue IS NOT NULL AND revenue > 0
    """)

    return con


# =============================================================================
# ANALYSIS 1: Formal Extensive Margin Regression
# =============================================================================
def analysis1(con):
    log("\n" + "=" * 70)
    log("ANALYSIS 1: Formal Extensive Margin Regression")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    # All firm-years, excluding Ukraine-treated from controls
    # FIX: Sample FIRMS once (not firm-years) to keep a stable control panel
    reg_df = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0
            ORDER BY HASH(inn) LIMIT 300000
        )
        SELECT inn, year, has_revenue, western, cem_weight
        FROM panel
        WHERE western = 1
        UNION ALL
        SELECT p.inn, p.year, p.has_revenue, p.western, p.cem_weight
        FROM panel p
        INNER JOIN control_firms cf ON p.inn = cf.inn
    """).fetchdf()

    reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
    reg_df["year_int"] = reg_df["year"].astype(int)

    log(f"  Sample: {len(reg_df):,} rows")
    log(f"  Treated: {(reg_df.western == 1).sum():,} | Control: {(reg_df.western == 0).sum():,}")

    fit = pf.feols(
        "has_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )

    log(f"\n  pyfixest output:")
    log(fit.summary().__repr__()[:2000])

    parsed = extract_pyfixest_coefs(fit, ref_year=2021)
    print_coefs(parsed, "Extensive margin (has_revenue), CEM-weighted, firm-clustered")

    # Save
    rows = [{"year": yr, "coef": v["coef"], "se": v["se"], "pval": v["pval"]}
            for yr, v in sorted(parsed.items())]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "analysis1_extensive_regression.csv"), index=False)

    n_obs = fit._N
    log(f"\n  Key result: N={n_obs}")
    for yr in [2022, 2023, 2024]:
        if yr in parsed:
            v = parsed[yr]
            log(f"    {yr}: coef={v['coef']:.4f}, SE={v['se']:.4f}, p={v['pval']:.4f}")

    del reg_df; gc.collect()
    log(f"  Analysis 1 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return parsed


# =============================================================================
# ANALYSIS 2: Sector Heterogeneity in Intensive Margin
# =============================================================================
def analysis2(con):
    log("\n" + "=" * 70)
    log("ANALYSIS 2: Sector Heterogeneity in Intensive Margin")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    # Intensive margin sample, excluding Ukraine-treated
    # FIX: Sample FIRMS once for stable control panel
    reg_df = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL
            ORDER BY HASH(inn) LIMIT 200000
        )
        SELECT inn, year, log_revenue, western, cem_weight, okved_section
        FROM panel
        WHERE log_revenue IS NOT NULL
          AND (western = 1
               OR inn IN (SELECT inn FROM control_firms))
    """).fetchdf()

    # Create sector-specific treatment dummies
    reg_df["is_extractive"] = (reg_df["okved_section"] == "B").astype(int)
    reg_df["is_manufacturing"] = (reg_df["okved_section"] == "C").astype(int)
    reg_df["is_services"] = (~reg_df["okved_section"].isin(["B", "C"])).astype(int)

    reg_df["western_extractive"] = reg_df["western"] * reg_df["is_extractive"]
    reg_df["western_manufacturing"] = reg_df["western"] * reg_df["is_manufacturing"]
    reg_df["western_services"] = reg_df["western"] * reg_df["is_services"]

    reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
    reg_df["year_int"] = reg_df["year"].astype(int)

    # Count treated by sector
    treated = reg_df[reg_df.western == 1]
    log(f"  Sample: {len(reg_df):,} rows")
    log(f"  Western treated by sector:")
    log(f"    Extractive (B):    {(treated.is_extractive == 1).sum()}")
    log(f"    Manufacturing (C): {(treated.is_manufacturing == 1).sum()}")
    log(f"    Services (other):  {(treated.is_services == 1).sum()}")

    # Run combined regression with 3 sector interactions
    fit = pf.feols(
        "log_revenue ~ i(year_int, western_extractive, ref=2021) + "
        "i(year_int, western_manufacturing, ref=2021) + "
        "i(year_int, western_services, ref=2021) | inn_id + year_int",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )

    log(f"\n  pyfixest output:")
    log(fit.summary().__repr__()[:3000])

    # Parse coefficients by sector
    coefs = fit.coef()
    ses = fit.se()
    pvals = fit.pvalue()

    sector_results = {"extractive": {}, "manufacturing": {}, "services": {}}
    for idx in coefs.index:
        bracket_years = re.findall(r'\[(\d{4})\]', str(idx))
        if not bracket_years:
            continue
        yr = int(bracket_years[0])
        if yr == 2021:
            continue

        if "western_extractive" in str(idx):
            sector = "extractive"
        elif "western_manufacturing" in str(idx):
            sector = "manufacturing"
        elif "western_services" in str(idx):
            sector = "services"
        else:
            continue

        sector_results[sector][yr] = {
            "coef": coefs[idx], "se": ses[idx], "pval": pvals[idx]
        }

    # Add reference year
    for s in sector_results:
        sector_results[s][2021] = {"coef": 0.0, "se": 0.0, "pval": np.nan}

    for sector_name, parsed in sector_results.items():
        print_coefs(parsed, f"Sector: {sector_name}")

    # Save
    save_rows = []
    for sector_name, parsed in sector_results.items():
        for yr, v in sorted(parsed.items()):
            save_rows.append({"sector": sector_name, "year": yr,
                              "coef": v["coef"], "se": v["se"], "pval": v["pval"]})
    pd.DataFrame(save_rows).to_csv(os.path.join(OUT, "analysis2_sector_heterogeneity.csv"), index=False)

    # Key post-2022 averages
    log(f"\n  Post-2022 average coefficients by sector:")
    for sector_name, parsed in sector_results.items():
        post_coefs = [v["coef"] for yr, v in parsed.items() if yr >= 2022]
        avg = np.mean(post_coefs) if post_coefs else np.nan
        log(f"    {sector_name}: {avg:.4f}")

    del reg_df; gc.collect()
    log(f"  Analysis 2 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return sector_results


# =============================================================================
# ANALYSIS 3: Revenue in USD Terms (FX Test)
# =============================================================================
def analysis3(con):
    log("\n" + "=" * 70)
    log("ANALYSIS 3: Revenue in USD Terms (FX Test)")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    log(f"  USD/RUB rates used: {USDRUB}")

    # Build USD revenue in DuckDB
    usdrub_cases = " ".join([f"WHEN year = {yr} THEN {rate}" for yr, rate in USDRUB.items()])
    con.execute(f"""
        CREATE OR REPLACE TABLE panel_usd AS
        SELECT *,
            revenue / (CASE {usdrub_cases} END) AS revenue_usd,
            CASE WHEN revenue > 0 THEN
                LN(revenue / (CASE {usdrub_cases} END))
            END AS log_revenue_usd
        FROM panel
    """)

    # Compare RUB vs USD means for treated
    means = con.execute("""
        SELECT year,
            AVG(CASE WHEN western = 1 AND log_revenue IS NOT NULL THEN log_revenue END) AS mean_log_rub_w,
            AVG(CASE WHEN western = 1 AND log_revenue_usd IS NOT NULL THEN log_revenue_usd END) AS mean_log_usd_w,
            AVG(CASE WHEN western = 0 AND ukraine_only = 0 AND log_revenue IS NOT NULL THEN log_revenue END) AS mean_log_rub_c,
            AVG(CASE WHEN western = 0 AND ukraine_only = 0 AND log_revenue_usd IS NOT NULL THEN log_revenue_usd END) AS mean_log_usd_c
        FROM panel_usd
        GROUP BY year ORDER BY year
    """).fetchdf()
    log(f"\n  RUB vs USD mean log revenue:")
    log(means.to_string(index=False))

    # pyfixest: USD-denominated intensive margin
    # FIX: Require BOTH log_revenue AND log_revenue_usd non-null for same-sample comparison
    # FIX: Sample FIRMS once for stable control panel
    reg_df = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel_usd
            WHERE western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL AND log_revenue_usd IS NOT NULL
            ORDER BY HASH(inn) LIMIT 200000
        )
        SELECT inn, year, log_revenue_usd, log_revenue, western, cem_weight
        FROM panel_usd
        WHERE log_revenue IS NOT NULL
          AND log_revenue_usd IS NOT NULL
          AND (western = 1
               OR inn IN (SELECT inn FROM control_firms))
    """).fetchdf()

    reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
    reg_df["year_int"] = reg_df["year"].astype(int)

    log(f"  Sample: {len(reg_df):,} rows")

    # USD regression
    fit_usd = pf.feols(
        "log_revenue_usd ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )
    log(f"\n  USD-denominated pyfixest output:")
    log(fit_usd.summary().__repr__()[:2000])

    parsed_usd = extract_pyfixest_coefs(fit_usd, ref_year=2021)
    print_coefs(parsed_usd, "Intensive margin (log USD revenue), CEM-weighted, firm-clustered")

    # RUB regression for comparison (same sample)
    fit_rub = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )
    parsed_rub = extract_pyfixest_coefs(fit_rub, ref_year=2021)
    print_coefs(parsed_rub, "Intensive margin (log RUB revenue), same sample for comparison")

    # Save
    save_rows = []
    for yr in sorted(set(list(parsed_usd.keys()) + list(parsed_rub.keys()))):
        row = {"year": yr}
        if yr in parsed_usd:
            row["usd_coef"] = parsed_usd[yr]["coef"]
            row["usd_se"] = parsed_usd[yr]["se"]
            row["usd_pval"] = parsed_usd[yr]["pval"]
        if yr in parsed_rub:
            row["rub_coef"] = parsed_rub[yr]["coef"]
            row["rub_se"] = parsed_rub[yr]["se"]
            row["rub_pval"] = parsed_rub[yr]["pval"]
        save_rows.append(row)
    pd.DataFrame(save_rows).to_csv(os.path.join(OUT, "analysis3_usd_vs_rub.csv"), index=False)

    log(f"\n  Post-2022 comparison:")
    for yr in [2022, 2023, 2024]:
        rub = parsed_rub.get(yr, {})
        usd = parsed_usd.get(yr, {})
        log(f"    {yr}: RUB coef={rub.get('coef',0):.4f} (p={rub.get('pval',1):.4f}) | "
            f"USD coef={usd.get('coef',0):.4f} (p={usd.get('pval',1):.4f})")

    del reg_df; gc.collect()
    log(f"  Analysis 3 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return parsed_usd, parsed_rub


# =============================================================================
# ANALYSIS 4: Filing Decomposition by Firm Size
# =============================================================================
def analysis4(con):
    log("\n" + "=" * 70)
    log("ANALYSIS 4: Filing Decomposition by Firm Size")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    # Check quartile distribution
    q_dist = con.execute("""
        SELECT fq.rev_quartile,
               COUNT(*) as n_firms,
               SUM(CASE WHEN p.western = 1 THEN 1 ELSE 0 END) as n_western
        FROM firm_quartile fq
        INNER JOIN panel p ON fq.inn = p.inn AND p.year = 2021
        GROUP BY fq.rev_quartile
        ORDER BY fq.rev_quartile
    """).fetchdf()
    log(f"\n  Revenue quartile distribution (2021):")
    log(q_dist.to_string(index=False))

    results = {}

    for quartile, label in [(4, "Large (Q4)"), (1, "Small (Q1)")]:
        log(f"\n  --- {label} ---")

        # FIX: Sample FIRMS once for stable control panel
        reg_df = con.execute(f"""
            WITH control_firms AS (
                SELECT DISTINCT p.inn FROM panel p
                INNER JOIN firm_quartile fq ON p.inn = fq.inn
                WHERE fq.rev_quartile = {quartile}
                  AND p.western = 0 AND p.ukraine_only = 0
                ORDER BY HASH(p.inn) LIMIT 100000
            )
            SELECT p.inn, p.year, p.filed, p.western, p.cem_weight
            FROM panel p
            INNER JOIN firm_quartile fq ON p.inn = fq.inn
            WHERE fq.rev_quartile = {quartile}
              AND (p.western = 1
                   OR p.inn IN (SELECT inn FROM control_firms))
        """).fetchdf()

        reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
        reg_df["year_int"] = reg_df["year"].astype(int)

        log(f"  Sample: {len(reg_df):,} rows ({(reg_df.western==1).sum()} treated)")

        fit = pf.feols(
            "filed ~ i(year_int, western, ref=2021) | inn_id + year_int",
            data=reg_df,
            weights="cem_weight",
            vcov={"CRV1": "inn_id"}
        )

        log(fit.summary().__repr__()[:2000])

        parsed = extract_pyfixest_coefs(fit, ref_year=2021)
        print_coefs(parsed, f"Filing DiD — {label}")
        results[label] = parsed

        del reg_df; gc.collect()

    # Save
    save_rows = []
    for label, parsed in results.items():
        for yr, v in sorted(parsed.items()):
            save_rows.append({"quartile": label, "year": yr,
                              "coef": v["coef"], "se": v["se"], "pval": v["pval"]})
    pd.DataFrame(save_rows).to_csv(os.path.join(OUT, "analysis4_filing_by_size.csv"), index=False)

    log(f"\n  Analysis 4 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return results


# =============================================================================
# ANALYSIS 5: Ukraine Dose-Response on Intensive Margin
# =============================================================================
def analysis5(con):
    log("\n" + "=" * 70)
    log("ANALYSIS 5: Ukraine Dose-Response on Intensive Margin")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    # Ukraine treatment on intensive margin, excluding Western-treated
    # FIX: Sample FIRMS once for stable control panel
    reg_df = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL
            ORDER BY HASH(inn) LIMIT 200000
        )
        SELECT inn, year, log_revenue, ukraine_only, cem_weight
        FROM panel
        WHERE log_revenue IS NOT NULL
          AND western = 0
          AND (ukraine_only = 1
               OR inn IN (SELECT inn FROM control_firms))
    """).fetchdf()

    reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
    reg_df["year_int"] = reg_df["year"].astype(int)

    log(f"  Sample: {len(reg_df):,} rows")
    log(f"  Ukraine-treated: {(reg_df.ukraine_only == 1).sum():,} | Control: {(reg_df.ukraine_only == 0).sum():,}")

    fit = pf.feols(
        "log_revenue ~ i(year_int, ukraine_only, ref=2021) | inn_id + year_int",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )

    log(f"\n  pyfixest output:")
    log(fit.summary().__repr__()[:2000])

    parsed = extract_pyfixest_coefs(fit, ref_year=2021)
    print_coefs(parsed, "Ukraine intensive margin (log RUB revenue), CEM-weighted, firm-clustered")

    # Save
    rows = [{"year": yr, "coef": v["coef"], "se": v["se"], "pval": v["pval"]}
            for yr, v in sorted(parsed.items())]
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "analysis5_ukraine_intensive.csv"), index=False)

    # Compare with Western result
    log(f"\n  Dose-response comparison (post-2022 averages):")
    post_ukraine = np.mean([v["coef"] for yr, v in parsed.items() if yr >= 2022])
    log(f"    Ukraine-only average: {post_ukraine:.4f}")
    log(f"    (Compare with Western intensive margin from Analysis 1B in main script)")

    del reg_df; gc.collect()
    log(f"  Analysis 5 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return parsed


# =============================================================================
# MAIN
# =============================================================================
def main():
    log("=" * 70)
    log("Phase 5: Additional Analyses for Reframed Sanctions Paper")
    log(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Memory at start: {mem_mb():.0f} MB")
    log("=" * 70)

    t_start = time.time()

    con = build_panel()

    # Analysis 1: Formal extensive margin
    a1 = analysis1(con)

    # Analysis 2: Sector heterogeneity
    a2 = analysis2(con)

    # Analysis 3: USD revenue (FX test)
    a3_usd, a3_rub = analysis3(con)

    # Analysis 4: Filing decomposition by firm size  (reuses filing panel approach)
    a4 = analysis4(con)

    # Analysis 5: Ukraine dose-response on intensive margin
    a5 = analysis5(con)

    # ── Final Summary ─────────────────────────────────────────────────────
    log("\n" + "=" * 70)
    log("FINAL SUMMARY")
    log("=" * 70)

    log("\n  Analysis 1 — Extensive Margin (has_revenue):")
    for yr in [2022, 2023, 2024]:
        v = a1.get(yr, {})
        sig = "*" if v.get("pval", 1) < 0.05 else ""
        log(f"    {yr}: {v.get('coef',0):+.4f} (SE={v.get('se',0):.4f}, p={v.get('pval',1):.4f}) {sig}")

    log("\n  Analysis 2 — Sector Heterogeneity (post-2022 averages):")
    for sector, parsed in a2.items():
        post = [v["coef"] for yr, v in parsed.items() if yr >= 2022]
        log(f"    {sector:20s}: {np.mean(post):+.4f}")

    log("\n  Analysis 3 — FX Test (post-2022):")
    for yr in [2022, 2023, 2024]:
        rub = a3_rub.get(yr, {})
        usd = a3_usd.get(yr, {})
        log(f"    {yr}: RUB {rub.get('coef',0):+.4f} (p={rub.get('pval',1):.3f}) | "
            f"USD {usd.get('coef',0):+.4f} (p={usd.get('pval',1):.3f})")

    log("\n  Analysis 4 — Filing by Size:")
    for label, parsed in a4.items():
        post = [v["coef"] for yr, v in parsed.items() if yr >= 2022]
        log(f"    {label:15s}: avg post coef = {np.mean(post):+.4f}")

    log("\n  Analysis 5 — Ukraine Dose-Response (intensive margin):")
    for yr in [2022, 2023, 2024]:
        v = a5.get(yr, {})
        sig = "*" if v.get("pval", 1) < 0.05 else ""
        log(f"    {yr}: {v.get('coef',0):+.4f} (SE={v.get('se',0):.4f}, p={v.get('pval',1):.4f}) {sig}")

    con.close()
    elapsed = time.time() - t_start
    log(f"\n{'='*70}")
    log(f"ALL DONE in {elapsed/60:.1f} minutes.")
    log(f"Output in: {OUT}/")
    log(f"{'='*70}")


if __name__ == "__main__":
    main()
