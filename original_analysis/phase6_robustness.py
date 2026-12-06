#!/usr/bin/env python3
"""
Phase 6: Pre-Writing Robustness Checks
=======================================
Must-do items from PRE_WRITING_CHECKLIST.md:

  Stage 1: Diagnose `filed` variable (82% → 55% pre-sanctions drop)
  Stage 2: Treatment group validation (top sanctioned firms in/out)
  Stage 3: Placebo test — randomization inference, 500 iterations
  Stage 4: Within-industry test — 2-digit OKVED × year FE
  Stage 5: Size-interaction test — treatment × firm size quartile
  Stage 6: Cash and profitability — ROA, cash ratio, leverage, gross margin

Memory-safe: panel built in DuckDB, small DataFrames extracted for pyfixest.
"""

import os, sys, json, time, gc, re, warnings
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
    """Extract year-indexed coefficients from a pyfixest fit."""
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
    if label:
        log(f"\n  {label}:")
    log(f"  {'Year':>6}  {'Coef':>10}  {'SE':>10}  {'p-value':>10}  {'Sig':>4}")
    log(f"  {'----':>6}  {'----':>10}  {'----':>10}  {'-------':>10}  {'---':>4}")
    for yr in sorted(parsed.keys()):
        v = parsed[yr]
        sig = "***" if v["pval"] < 0.001 else ("**" if v["pval"] < 0.01 else ("*" if v["pval"] < 0.05 else ("+" if v["pval"] < 0.1 else "")))
        log(f"  {yr:>6}  {v['coef']:>10.4f}  {v['se']:>10.4f}  {v['pval']:>10.4f}  {sig:>4}")


# =============================================================================
# STAGE 1: Diagnose `filed` Variable
# =============================================================================
def stage1_filed_diagnosis():
    log("\n" + "=" * 70)
    log("STAGE 1: Diagnose `filed` Variable")
    log("=" * 70)

    import duckdb
    con = duckdb.connect()
    t0 = time.time()

    clean_inns_path = os.path.join(OUT, "sanctioned_inns_strict_clean.txt")
    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")

    # 1A: Filed distribution by year for Western-sanctioned firms (raw data)
    log("\n  1A: Filed status by year for Western-sanctioned firms (raw RFSD):")
    r = con.execute(f"""
        SELECT r.year,
               CAST(r.filed AS INT) AS filed,
               COUNT(*) AS n_rows,
               SUM(CASE WHEN r.line_2110 IS NOT NULL AND CAST(r.line_2110 AS DOUBLE) != 0
                        THEN 1 ELSE 0 END) AS has_revenue,
               SUM(CASE WHEN r.line_1600 IS NOT NULL AND CAST(r.line_1600 AS DOUBLE) != 0
                        THEN 1 ELSE 0 END) AS has_assets,
               SUM(CASE WHEN r.line_2400 IS NOT NULL AND CAST(r.line_2400 AS DOUBLE) != 0
                        THEN 1 ELSE 0 END) AS has_net_income
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        WHERE r.inn IN (
            SELECT TRIM(column0) FROM read_csv_auto('{clean_inns_path}', header=false)
        )
        AND r.year BETWEEN 2018 AND 2024
        GROUP BY r.year, CAST(r.filed AS INT)
        ORDER BY r.year, filed
    """).fetchdf()
    log(r.to_string(index=False))

    # 1B: Compare with the CEM-matched panel (which only has CEM-matched firms)
    log("\n  1B: CEM-matched Western firms — filing by year:")
    r2 = con.execute(f"""
        SELECT r.year,
               COUNT(DISTINCT r.inn) AS n_firms,
               SUM(CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END) AS n_filed,
               SUM(CASE WHEN NOT CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END) AS n_not_filed,
               ROUND(100.0 * SUM(CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END)
                     / COUNT(*), 1) AS pct_filed
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE cem.sanctions_tier = 'western'
          AND r.year BETWEEN 2018 AND 2024
        GROUP BY r.year
        ORDER BY r.year
    """).fetchdf()
    log(r2.to_string(index=False))

    # 1C: What does filed=0 mean? Check if rows exist with filed=0 but have financial data
    log("\n  1C: Filed=0 rows — do they have any financial data?")
    r3 = con.execute(f"""
        SELECT r.year,
               COUNT(*) AS n_unfiled,
               SUM(CASE WHEN r.line_2110 IS NOT NULL AND CAST(r.line_2110 AS DOUBLE) != 0
                        THEN 1 ELSE 0 END) AS has_revenue,
               SUM(CASE WHEN r.line_1600 IS NOT NULL AND CAST(r.line_1600 AS DOUBLE) != 0
                        THEN 1 ELSE 0 END) AS has_assets,
               SUM(CASE WHEN r.line_2400 IS NOT NULL AND CAST(r.line_2400 AS DOUBLE) != 0
                        THEN 1 ELSE 0 END) AS has_income,
               -- Check if row has ANY non-null financial line
               SUM(CASE WHEN COALESCE(r.line_1600, r.line_2110, r.line_2400, r.line_1300) IS NOT NULL
                        THEN 1 ELSE 0 END) AS has_any_financial
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE cem.sanctions_tier = 'western'
          AND NOT CAST(r.filed AS BOOLEAN)
          AND r.year BETWEEN 2018 AND 2024
        GROUP BY r.year
        ORDER BY r.year
    """).fetchdf()
    log(r3.to_string(index=False))

    # 1D: Check if the 2018→2019 drop is specific to Western firms or affects all firms
    log("\n  1D: Filing rate across ALL firms (not just sanctioned) — is 2018→2019 drop universal?")
    r4 = con.execute(f"""
        SELECT r.year,
               COUNT(*) AS n_total,
               SUM(CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END) AS n_filed,
               ROUND(100.0 * SUM(CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END)
                     / COUNT(*), 1) AS pct_filed
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        WHERE r.year BETWEEN 2018 AND 2024
        GROUP BY r.year
        ORDER BY r.year
    """).fetchdf()
    log(r4.to_string(index=False))

    # 1E: Within CEM balanced panel — same firms every year
    log("\n  1E: Balanced panel (firms present in ALL 7 years) — filing rate:")
    r5 = con.execute(f"""
        WITH firm_years AS (
            SELECT r.inn, COUNT(DISTINCT r.year) AS n_years
            FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
            INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
            WHERE cem.sanctions_tier = 'western'
              AND r.year BETWEEN 2018 AND 2024
            GROUP BY r.inn
            HAVING n_years = 7
        )
        SELECT r.year,
               COUNT(DISTINCT r.inn) AS n_firms,
               SUM(CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END) AS n_filed,
               ROUND(100.0 * SUM(CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END)
                     / COUNT(*), 1) AS pct_filed
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN firm_years fy ON r.inn = fy.inn
        WHERE r.year BETWEEN 2018 AND 2024
        GROUP BY r.year
        ORDER BY r.year
    """).fetchdf()
    log(r5.to_string(index=False))

    con.close()
    log(f"\n  Stage 1 done in {time.time()-t0:.1f}s")


# =============================================================================
# STAGE 2: Treatment Group Validation
# =============================================================================
def stage2_treatment_validation():
    log("\n" + "=" * 70)
    log("STAGE 2: Treatment Group Validation")
    log("=" * 70)

    import duckdb
    t0 = time.time()

    # Load sanctions JSON
    json_path = os.path.join(OUT, "russian_sanctioned_companies.json")
    with open(json_path) as f:
        sanctions_data = json.load(f)

    # Load clean INN list
    clean_inns_path = os.path.join(OUT, "sanctioned_inns_strict_clean.txt")
    with open(clean_inns_path) as f:
        clean_inns = set(l.strip() for l in f if l.strip())

    # Load CEM-matched firms
    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")
    cem_df = pd.read_csv(cem_path)
    cem_western = set(cem_df[cem_df.sanctions_tier == 'western']['inn'].astype(str))

    # Major sanctioned Russian companies to check
    major_companies = [
        "Газпром", "Gazprom",
        "Роснефть", "Rosneft",
        "Лукойл", "Lukoil", "ЛУКОЙЛ",
        "Новатэк", "Novatek", "НОВАТЭК",
        "Сургутнефтегаз", "Surgutneftegaz",
        "Транснефть", "Transneft",
        "Ростех", "Rostec",
        "Алмаз-Антей", "Almaz-Antey",
        "РЖД", "Russian Railways", "Российские железные дороги",
        "Росатом", "Rosatom",
        "Норильский никель", "Nornickel", "Norilsk Nickel", "Норникель",
        "Русал", "Rusal", "РУСАЛ",
        "ВСМПО-Ависма", "VSMPO-Avisma",
        "КАМАЗ", "Kamaz",
        "Уралвагонзавод", "Uralvagonzavod",
        "Объединённая авиастроительная корпорация", "United Aircraft",
        "Объединённая судостроительная корпорация", "United Shipbuilding",
        "Совкомфлот", "Sovcomflot",
        "Аэрофлот", "Aeroflot",
        "Почта России", "Russian Post",
        "Ростелеком", "Rostelecom",
        "Сбербанк", "Sberbank",
        "ВТБ", "VTB",
        "Газпромбанк", "Gazprombank",
        "Татнефть", "Tatneft",
    ]

    log("\n  Searching for major sanctioned companies in the data...")
    log(f"  {'Company':<45} {'INN':<15} {'In strict?':<12} {'In CEM?':<10} {'Datasets'}")
    log(f"  {'-'*45} {'-'*15} {'-'*12} {'-'*10} {'-'*30}")

    found_companies = {}

    for entity in sanctions_data:
        names = entity.get("names", [])
        name_str = " ".join(n.lower() for n in names)

        for search_term in major_companies:
            if search_term.lower() in name_str:
                inns = entity.get("inn", [])
                datasets = entity.get("datasets", [])
                company_key = search_term

                if company_key not in found_companies:
                    for inn in inns:
                        inn_str = str(inn).strip()
                        in_strict = "YES" if inn_str in clean_inns else "NO"
                        in_cem = "YES" if inn_str in cem_western else "NO"
                        ds_short = ", ".join(d.replace("_sanctions", "").replace("_sdn", "")[:10] for d in datasets[:3])

                        found_companies[company_key] = True
                        log(f"  {search_term:<45} {inn_str:<15} {in_strict:<12} {in_cem:<10} {ds_short}")
                break

    # Check coverage in RFSD using DuckDB
    log("\n  Checking if all clean strict INNs appear in RFSD (any year)...")
    con = duckdb.connect()
    coverage = con.execute(f"""
        WITH strict AS (
            SELECT TRIM(column0) AS inn FROM read_csv_auto('{clean_inns_path}', header=false)
        ),
        rfsd_inns AS (
            SELECT DISTINCT inn FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true)
            WHERE year BETWEEN 2018 AND 2024
        )
        SELECT
            COUNT(DISTINCT s.inn) AS n_strict,
            COUNT(DISTINCT CASE WHEN ri.inn IS NOT NULL THEN s.inn END) AS n_in_rfsd,
            COUNT(DISTINCT CASE WHEN ri.inn IS NULL THEN s.inn END) AS n_missing
        FROM strict s
        LEFT JOIN rfsd_inns ri ON s.inn = ri.inn
    """).fetchdf()
    log(f"  Strict list: {coverage['n_strict'].iloc[0]} INNs")
    log(f"  Found in RFSD: {coverage['n_in_rfsd'].iloc[0]}")
    log(f"  Missing from RFSD: {coverage['n_missing'].iloc[0]}")

    # Of those in RFSD, how many made it through CEM matching?
    coverage2 = con.execute(f"""
        WITH strict AS (
            SELECT TRIM(column0) AS inn FROM read_csv_auto('{clean_inns_path}', header=false)
        ),
        cem AS (
            SELECT inn FROM read_csv_auto('{cem_path}')
            WHERE sanctions_tier = 'western'
        )
        SELECT
            COUNT(DISTINCT s.inn) AS n_strict,
            COUNT(DISTINCT CASE WHEN c.inn IS NOT NULL THEN s.inn END) AS n_in_cem,
            COUNT(DISTINCT CASE WHEN c.inn IS NULL THEN s.inn END) AS n_dropped_by_cem
        FROM strict s
        LEFT JOIN cem c ON s.inn = c.inn
    """).fetchdf()
    log(f"\n  After CEM matching:")
    log(f"  In CEM: {coverage2['n_in_cem'].iloc[0]}")
    log(f"  Dropped by CEM: {coverage2['n_dropped_by_cem'].iloc[0]}")

    # Why were firms dropped? Check if they had revenue in 2021
    dropped_reasons = con.execute(f"""
        WITH strict AS (
            SELECT TRIM(column0) AS inn FROM read_csv_auto('{clean_inns_path}', header=false)
        ),
        cem AS (
            SELECT inn FROM read_csv_auto('{cem_path}')
            WHERE sanctions_tier = 'western'
        ),
        dropped AS (
            SELECT s.inn FROM strict s
            LEFT JOIN cem c ON s.inn = c.inn
            WHERE c.inn IS NULL
        )
        SELECT
            COUNT(*) AS n_dropped,
            SUM(CASE WHEN r.inn IS NOT NULL THEN 1 ELSE 0 END) AS in_rfsd_2021,
            SUM(CASE WHEN r.inn IS NOT NULL AND CAST(r.line_2110 AS DOUBLE) > 0
                     THEN 1 ELSE 0 END) AS has_revenue_2021,
            SUM(CASE WHEN r.inn IS NULL THEN 1 ELSE 0 END) AS not_in_rfsd_2021
        FROM dropped d
        LEFT JOIN read_parquet('{DATA}/year=2021/part-0.parquet') r ON d.inn = r.inn
    """).fetchdf()
    log(f"  Dropped firms diagnosis:")
    log(f"    Not in RFSD 2021: {dropped_reasons['not_in_rfsd_2021'].iloc[0]}")
    log(f"    In RFSD 2021 but no revenue: {dropped_reasons['in_rfsd_2021'].iloc[0] - dropped_reasons['has_revenue_2021'].iloc[0]}")
    log(f"    In RFSD 2021 with revenue (CEM cell mismatch): {dropped_reasons['has_revenue_2021'].iloc[0]}")

    con.close()
    log(f"\n  Stage 2 done in {time.time()-t0:.1f}s")


# =============================================================================
# BUILD PANEL (shared across Stages 3-6)
# =============================================================================
def build_panel():
    """Build CEM-matched panel with extra financial variables."""
    import duckdb
    con = duckdb.connect()

    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")

    log("\n  Building extended panel for robustness checks...")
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
            r.region,
            LEFT(r.okved, 2) AS okved2,
            -- Financial variables for profitability analysis
            CAST(r.line_2120 AS DOUBLE) AS cogs,
            CAST(r.line_2400 AS DOUBLE) AS net_income,
            CAST(r.line_1600 AS DOUBLE) AS total_assets,
            CAST(r.line_1250 AS DOUBLE) AS cash,
            CAST(r.line_1400 AS DOUBLE) AS lt_liabilities,
            CAST(r.line_1500 AS DOUBLE) AS st_liabilities
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
    """)

    n = con.execute("SELECT COUNT(*) FROM panel").fetchone()[0]
    n_firms = con.execute("SELECT COUNT(DISTINCT inn) FROM panel").fetchone()[0]
    n_western = con.execute("SELECT COUNT(DISTINCT inn) FROM panel WHERE western=1").fetchone()[0]
    log(f"  Panel: {n:,} rows, {n_firms:,} firms ({n_western} western). Built in {time.time()-t0:.1f}s")

    # Add 2021 revenue quartile
    con.execute("""
        CREATE TABLE firm_quartile AS
        SELECT inn,
               NTILE(4) OVER (ORDER BY revenue) AS rev_quartile
        FROM panel
        WHERE year = 2021 AND revenue IS NOT NULL AND revenue > 0
    """)

    return con


# =============================================================================
# STAGE 3: Placebo Test (Randomization Inference)
# =============================================================================
def stage3_placebo(con, n_iter=500):
    log("\n" + "=" * 70)
    log(f"STAGE 3: Placebo Test ({n_iter} iterations)")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    # Step 1: Get sector distribution of treated firms in intensive margin
    # FIX: Use modal sector per firm to avoid double-counting firms
    # that change OKVED across years (190 firms affected)
    sector_dist = con.execute("""
        WITH firm_sector AS (
            SELECT inn, okved_section, COUNT(*) AS n_years
            FROM panel
            WHERE western = 1 AND log_revenue IS NOT NULL
            GROUP BY inn, okved_section
        ),
        firm_modal_sector AS (
            SELECT inn, okved_section
            FROM (
                SELECT inn, okved_section,
                       ROW_NUMBER() OVER (PARTITION BY inn ORDER BY n_years DESC) AS rn
                FROM firm_sector
            ) sub
            WHERE rn = 1
        )
        SELECT okved_section, COUNT(DISTINCT inn) AS n_treated
        FROM firm_modal_sector
        GROUP BY okved_section
        ORDER BY n_treated DESC
    """).fetchdf()
    log(f"\n  Treated firms by sector (intensive margin sample):")
    log(sector_dist.to_string(index=False))
    n_treated_total = sector_dist['n_treated'].sum()
    log(f"  Total treated firms with revenue: {n_treated_total}")

    # Step 2: Build control-only panel for placebo
    # Use 50K control firms (stable sample across all years) for speed
    log(f"\n  Building control-only panel for placebo (50K firms)...")
    placebo_panel = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL
            ORDER BY HASH(inn || 'placebo_seed') LIMIT 50000
        )
        SELECT p.inn, p.year, p.log_revenue, p.cem_weight, p.okved_section
        FROM panel p
        INNER JOIN control_firms cf ON p.inn = cf.inn
        WHERE p.log_revenue IS NOT NULL
    """).fetchdf()

    log(f"  Placebo panel: {len(placebo_panel):,} rows, "
        f"{placebo_panel.inn.nunique():,} firms")

    # Step 3: Compute real coefficient for comparison
    log(f"\n  Computing real pooled coefficient...")
    real_panel = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL
            ORDER BY HASH(inn || 'placebo_seed') LIMIT 50000
        )
        SELECT p.inn, p.year, p.log_revenue, p.western, p.cem_weight
        FROM panel p
        WHERE p.log_revenue IS NOT NULL
          AND (p.western = 1 OR p.inn IN (SELECT inn FROM control_firms))
    """).fetchdf()

    real_panel["inn_id"] = real_panel["inn"].astype("category").cat.codes
    real_panel["year_int"] = real_panel["year"].astype(int)
    real_panel["western_post"] = real_panel["western"] * (real_panel["year"] >= 2022).astype(int)

    fit_real = pf.feols(
        "log_revenue ~ western_post | inn_id + year_int",
        data=real_panel,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )
    real_coef = fit_real.coef()["western_post"]
    real_se = fit_real.se()["western_post"]
    real_pval = fit_real.pvalue()["western_post"]
    log(f"  Real pooled coefficient: {real_coef:.4f} (SE={real_se:.4f}, p={real_pval:.4f})")

    del real_panel; gc.collect()

    # Step 4: Prepare for placebo iterations
    # Get list of control firms by sector for stratified sampling
    firm_sectors = placebo_panel.groupby("inn")["okved_section"].first().reset_index()
    sector_to_firms = {}
    for sector in firm_sectors["okved_section"].unique():
        sector_to_firms[sector] = firm_sectors[firm_sectors.okved_section == sector]["inn"].values

    # Build sector-count target from actual treated distribution
    sector_target = dict(zip(sector_dist["okved_section"], sector_dist["n_treated"]))

    # Pre-compute IDs for the placebo panel
    placebo_panel["inn_id"] = placebo_panel["inn"].astype("category").cat.codes
    placebo_panel["year_int"] = placebo_panel["year"].astype(int)
    post_mask = (placebo_panel["year"] >= 2022).astype(int).values

    # Step 5: Run placebo iterations
    log(f"\n  Running {n_iter} placebo iterations...")
    placebo_coefs = []
    rng = np.random.default_rng(seed=42)

    t_iter_start = time.time()
    for i in range(n_iter):
        # Stratified random assignment: match sector distribution of real treated
        placebo_treated = set()
        for sector, n_needed in sector_target.items():
            available = sector_to_firms.get(sector, np.array([]))
            if len(available) == 0:
                continue
            n_sample = min(n_needed, len(available))
            sampled = rng.choice(available, size=n_sample, replace=False)
            placebo_treated.update(sampled)

        # Create treatment indicator
        placebo_panel["placebo_western"] = placebo_panel["inn"].isin(placebo_treated).astype(int)
        placebo_panel["placebo_post"] = (placebo_panel["placebo_western"].values * post_mask)

        # Run pooled DiD
        try:
            fit_p = pf.feols(
                "log_revenue ~ placebo_post | inn_id + year_int",
                data=placebo_panel,
                weights="cem_weight",
                vcov={"CRV1": "inn_id"}
            )
            coef = fit_p.coef()["placebo_post"]
            placebo_coefs.append(coef)
        except Exception as e:
            log(f"    Iteration {i}: error — {e}")
            continue

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t_iter_start
            rate = (i + 1) / elapsed
            remaining = (n_iter - i - 1) / rate
            log(f"    {i+1}/{n_iter} done ({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)")

    placebo_coefs = np.array(placebo_coefs)
    log(f"\n  Completed {len(placebo_coefs)} valid iterations in {time.time()-t_iter_start:.1f}s")

    # Step 6: Compute results
    empirical_p = np.mean(placebo_coefs >= real_coef)
    log(f"\n  Placebo distribution:")
    log(f"    Mean:   {placebo_coefs.mean():.4f}")
    log(f"    Median: {np.median(placebo_coefs):.4f}")
    log(f"    Std:    {placebo_coefs.std():.4f}")
    log(f"    Min:    {placebo_coefs.min():.4f}")
    log(f"    Max:    {placebo_coefs.max():.4f}")
    log(f"    5th percentile:  {np.percentile(placebo_coefs, 5):.4f}")
    log(f"    95th percentile: {np.percentile(placebo_coefs, 95):.4f}")
    log(f"\n  Real coefficient: {real_coef:.4f}")
    log(f"  Empirical p-value (share of placebos >= real): {empirical_p:.4f}")
    log(f"  RESULT: {'PASS — real effect is outside placebo distribution' if empirical_p < 0.05 else 'FAIL — real effect is within placebo distribution'}")

    # Step 7: Save results
    pd.DataFrame({
        "placebo_coef": placebo_coefs
    }).to_csv(os.path.join(OUT, "placebo_coefficients.csv"), index=False)

    summary = pd.DataFrame([{
        "real_coef": real_coef,
        "real_se": real_se,
        "real_pval": real_pval,
        "placebo_mean": placebo_coefs.mean(),
        "placebo_std": placebo_coefs.std(),
        "placebo_p5": np.percentile(placebo_coefs, 5),
        "placebo_p95": np.percentile(placebo_coefs, 95),
        "empirical_p": empirical_p,
        "n_iterations": len(placebo_coefs),
    }])
    summary.to_csv(os.path.join(OUT, "placebo_summary.csv"), index=False)

    # Step 8: Plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(placebo_coefs, bins=50, color="steelblue", alpha=0.7,
                edgecolor="white", label=f"Placebo coefficients (n={len(placebo_coefs)})")
        ax.axvline(real_coef, color="red", linewidth=2, linestyle="--",
                   label=f"Real coefficient: {real_coef:.4f}")
        ax.axvline(np.percentile(placebo_coefs, 95), color="orange", linewidth=1,
                   linestyle=":", label=f"95th percentile: {np.percentile(placebo_coefs, 95):.4f}")
        ax.set_xlabel("Pooled DiD Coefficient (western × post)", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.set_title(f"Randomization Inference: Placebo Test ({n_iter} iterations)\n"
                     f"Empirical p-value: {empirical_p:.4f}", fontsize=13)
        ax.legend(fontsize=10)
        plt.tight_layout()
        fig.savefig(os.path.join(OUT, "figures", "placebo_histogram.png"), dpi=150)
        fig.savefig(os.path.join(OUT, "figures", "placebo_histogram.pdf"))
        plt.close(fig)
        log(f"  Histogram saved to figures/placebo_histogram.png")
    except Exception as e:
        log(f"  Warning: could not create plot — {e}")

    del placebo_panel; gc.collect()
    log(f"\n  Stage 3 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return {"real_coef": real_coef, "empirical_p": empirical_p,
            "placebo_mean": placebo_coefs.mean(), "placebo_std": placebo_coefs.std()}


# =============================================================================
# STAGE 4: Within-Industry Test (2-digit OKVED × year FE)
# =============================================================================
def stage4_within_industry(con):
    log("\n" + "=" * 70)
    log("STAGE 4: Within-Industry Test (2-digit OKVED × year FE)")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    # Check OKVED 2-digit distribution for treated firms
    okved2_dist = con.execute("""
        SELECT okved2, COUNT(DISTINCT inn) AS n_treated
        FROM panel
        WHERE western = 1 AND log_revenue IS NOT NULL
        GROUP BY okved2
        ORDER BY n_treated DESC
        LIMIT 20
    """).fetchdf()
    log(f"\n  Top 20 OKVED 2-digit codes for Western-treated firms:")
    log(okved2_dist.to_string(index=False))

    # Build regression sample with okved2_year FE
    reg_df = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL
            ORDER BY HASH(inn) LIMIT 200000
        )
        SELECT p.inn, p.year, p.log_revenue, p.western, p.cem_weight, p.okved2
        FROM panel p
        WHERE p.log_revenue IS NOT NULL
          AND (p.western = 1 OR p.inn IN (SELECT inn FROM control_firms))
    """).fetchdf()

    reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
    reg_df["year_int"] = reg_df["year"].astype(int)
    # Create OKVED2 × year interaction FE
    reg_df["okved2_year"] = reg_df["okved2"] + "_" + reg_df["year"].astype(str)
    reg_df["okved2_year_id"] = reg_df["okved2_year"].astype("category").cat.codes

    log(f"\n  Sample: {len(reg_df):,} rows, {reg_df.inn.nunique():,} firms")
    log(f"  Unique OKVED2 codes: {reg_df.okved2.nunique()}")
    log(f"  Unique OKVED2×year cells: {reg_df.okved2_year.nunique()}")

    # 4A: Baseline — broad OKVED section × year FE (for comparison)
    log(f"\n  4A: Baseline — firm + year FE only (no industry trends):")
    fit_base = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )
    parsed_base = extract_pyfixest_coefs(fit_base, ref_year=2021)
    print_coefs(parsed_base, "Baseline: firm + year FE")

    # 4B: With 2-digit OKVED × year FE
    log(f"\n  4B: With 2-digit OKVED × year FE (absorbs all sector-year trends):")
    fit_okved2 = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int + okved2_year_id",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )
    parsed_okved2 = extract_pyfixest_coefs(fit_okved2, ref_year=2021)
    print_coefs(parsed_okved2, "With OKVED2 × year FE")

    # Compare
    log(f"\n  Comparison (post-2022 coefficients):")
    log(f"  {'Year':>6}  {'Baseline':>10}  {'OKVED2×Year':>12}  {'Change':>10}  {'% change':>10}")
    for yr in [2022, 2023, 2024]:
        b = parsed_base.get(yr, {}).get("coef", 0)
        o = parsed_okved2.get(yr, {}).get("coef", 0)
        pct = ((o - b) / abs(b) * 100) if abs(b) > 0.001 else 0
        log(f"  {yr:>6}  {b:>10.4f}  {o:>12.4f}  {o-b:>10.4f}  {pct:>9.1f}%")

    # Save
    save_rows = []
    for yr in sorted(parsed_base.keys()):
        row = {"year": yr}
        v_b = parsed_base[yr]
        row["baseline_coef"] = v_b["coef"]
        row["baseline_se"] = v_b["se"]
        row["baseline_pval"] = v_b["pval"]
        v_o = parsed_okved2.get(yr, {})
        row["okved2yr_coef"] = v_o.get("coef", np.nan)
        row["okved2yr_se"] = v_o.get("se", np.nan)
        row["okved2yr_pval"] = v_o.get("pval", np.nan)
        save_rows.append(row)
    pd.DataFrame(save_rows).to_csv(os.path.join(OUT, "within_industry_test.csv"), index=False)

    del reg_df; gc.collect()
    log(f"\n  Stage 4 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return parsed_base, parsed_okved2


# =============================================================================
# STAGE 5: Size-Interaction Test
# =============================================================================
def stage5_size_interaction(con):
    log("\n" + "=" * 70)
    log("STAGE 5: Size-Interaction Test")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    # Build sample with size quartile
    reg_df = con.execute("""
        WITH control_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL
            ORDER BY HASH(inn) LIMIT 200000
        )
        SELECT p.inn, p.year, p.log_revenue, p.western, p.cem_weight,
               fq.rev_quartile
        FROM panel p
        LEFT JOIN firm_quartile fq ON p.inn = fq.inn
        WHERE p.log_revenue IS NOT NULL
          AND (p.western = 1 OR p.inn IN (SELECT inn FROM control_firms))
          AND fq.rev_quartile IS NOT NULL
    """).fetchdf()

    reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
    reg_df["year_int"] = reg_df["year"].astype(int)
    reg_df["large"] = (reg_df["rev_quartile"] == 4).astype(int)
    reg_df["western_large"] = reg_df["western"] * reg_df["large"]

    # Check distribution
    log(f"\n  Sample: {len(reg_df):,} rows")
    treated = reg_df[reg_df.western == 1]
    log(f"  Western treated: {treated.inn.nunique()} firms")
    log(f"    Q1 (small): {treated[treated.rev_quartile==1].inn.nunique()}")
    log(f"    Q2: {treated[treated.rev_quartile==2].inn.nunique()}")
    log(f"    Q3: {treated[treated.rev_quartile==3].inn.nunique()}")
    log(f"    Q4 (large): {treated[treated.rev_quartile==4].inn.nunique()}")

    # 5A: Base model — all treated firms together
    log(f"\n  5A: Pooled (all sizes together):")
    fit_pooled = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )
    parsed_pooled = extract_pyfixest_coefs(fit_pooled, ref_year=2021)
    print_coefs(parsed_pooled, "Pooled (all sizes)")

    # 5B: With size interaction — western + western×large
    log(f"\n  5B: With size interaction (base + large interaction):")
    fit_size = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) + "
        "i(year_int, western_large, ref=2021) | inn_id + year_int",
        data=reg_df,
        weights="cem_weight",
        vcov={"CRV1": "inn_id"}
    )

    # Parse base effect (small/medium firms) and large interaction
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
        entry = {"coef": coefs[idx], "se": ses[idx], "pval": pvals[idx]}
        if "western_large" in str(idx):
            parsed_large_delta[yr] = entry
        elif "western" in str(idx):
            parsed_base[yr] = entry

    parsed_base[2021] = {"coef": 0.0, "se": 0.0, "pval": np.nan}
    parsed_large_delta[2021] = {"coef": 0.0, "se": 0.0, "pval": np.nan}

    print_coefs(parsed_base, "Base effect (small/medium firms, Q1-Q3)")
    print_coefs(parsed_large_delta, "Additional effect for large firms (Q4 interaction)")

    # Total effect for large firms = base + delta
    log(f"\n  Total effect for large firms (base + delta):")
    log(f"  {'Year':>6}  {'Base':>10}  {'Delta':>10}  {'Total':>10}")
    for yr in sorted(parsed_base.keys()):
        b = parsed_base[yr]["coef"]
        d = parsed_large_delta.get(yr, {}).get("coef", 0)
        log(f"  {yr:>6}  {b:>10.4f}  {d:>10.4f}  {b+d:>10.4f}")

    # Save
    save_rows = []
    for yr in sorted(parsed_base.keys()):
        row = {"year": yr}
        row["base_coef"] = parsed_base[yr]["coef"]
        row["base_se"] = parsed_base[yr]["se"]
        row["base_pval"] = parsed_base[yr]["pval"]
        row["large_delta_coef"] = parsed_large_delta.get(yr, {}).get("coef", np.nan)
        row["large_delta_se"] = parsed_large_delta.get(yr, {}).get("se", np.nan)
        row["large_delta_pval"] = parsed_large_delta.get(yr, {}).get("pval", np.nan)
        save_rows.append(row)
    pd.DataFrame(save_rows).to_csv(os.path.join(OUT, "size_interaction_test.csv"), index=False)

    del reg_df; gc.collect()
    log(f"\n  Stage 5 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return parsed_base, parsed_large_delta


# =============================================================================
# STAGE 6: Cash and Profitability
# =============================================================================
def stage6_profitability(con):
    log("\n" + "=" * 70)
    log("STAGE 6: Cash and Profitability")
    log("=" * 70)

    import pyfixest as pf
    t0 = time.time()

    # Compute financial ratios in DuckDB
    con.execute("""
        CREATE OR REPLACE TABLE panel_fin AS
        SELECT *,
            -- ROA = net income / total assets
            CASE WHEN total_assets > 0 AND net_income IS NOT NULL
                 THEN net_income / total_assets END AS roa,
            -- Cash ratio = cash / total assets
            CASE WHEN total_assets > 0 AND cash IS NOT NULL AND cash >= 0
                 THEN cash / total_assets END AS cash_ratio,
            -- Leverage = (LT + ST liabilities) / total assets
            CASE WHEN total_assets > 0
                 THEN (COALESCE(lt_liabilities, 0) + COALESCE(st_liabilities, 0))
                      / total_assets END AS leverage,
            -- Gross margin = (revenue - COGS) / revenue
            CASE WHEN revenue > 0 AND cogs IS NOT NULL
                 THEN (revenue - ABS(cogs)) / revenue END AS gross_margin
        FROM panel
    """)

    # Check coverage
    coverage = con.execute("""
        SELECT
            COUNT(*) AS n_total,
            SUM(CASE WHEN roa IS NOT NULL THEN 1 ELSE 0 END) AS has_roa,
            SUM(CASE WHEN cash_ratio IS NOT NULL THEN 1 ELSE 0 END) AS has_cash,
            SUM(CASE WHEN leverage IS NOT NULL THEN 1 ELSE 0 END) AS has_leverage,
            SUM(CASE WHEN gross_margin IS NOT NULL THEN 1 ELSE 0 END) AS has_margin
        FROM panel_fin
        WHERE western = 1
    """).fetchdf()
    log(f"\n  Financial ratio coverage (Western-treated firm-years):")
    log(coverage.to_string(index=False))

    # Run each outcome as event study DiD
    outcomes = {
        "roa": "ROA (Net Income / Total Assets)",
        "cash_ratio": "Cash Ratio (Cash / Total Assets)",
        "leverage": "Leverage ((LT + ST liabilities) / Assets)",
        "gross_margin": "Gross Margin ((Revenue - COGS) / Revenue)",
    }

    all_results = {}

    for outcome_var, outcome_label in outcomes.items():
        log(f"\n  --- {outcome_label} ---")

        # Winsorize at 1st and 99th percentile to reduce outlier influence
        # and filter to non-null
        reg_df = con.execute(f"""
            WITH bounds AS (
                SELECT
                    PERCENTILE_CONT(0.01) WITHIN GROUP (ORDER BY {outcome_var}) AS p1,
                    PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY {outcome_var}) AS p99
                FROM panel_fin
                WHERE {outcome_var} IS NOT NULL
            ),
            control_firms AS (
                SELECT DISTINCT inn FROM panel_fin
                WHERE western = 0 AND ukraine_only = 0
                  AND {outcome_var} IS NOT NULL
                ORDER BY HASH(inn) LIMIT 200000
            )
            SELECT p.inn, p.year,
                   GREATEST(LEAST(p.{outcome_var}, b.p99), b.p1) AS outcome,
                   p.western, p.cem_weight
            FROM panel_fin p, bounds b
            WHERE p.{outcome_var} IS NOT NULL
              AND (p.western = 1 OR p.inn IN (SELECT inn FROM control_firms))
        """).fetchdf()

        reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
        reg_df["year_int"] = reg_df["year"].astype(int)

        log(f"  Sample: {len(reg_df):,} rows ({(reg_df.western==1).sum()} treated)")

        fit = pf.feols(
            "outcome ~ i(year_int, western, ref=2021) | inn_id + year_int",
            data=reg_df,
            weights="cem_weight",
            vcov={"CRV1": "inn_id"}
        )

        parsed = extract_pyfixest_coefs(fit, ref_year=2021)
        print_coefs(parsed, outcome_label)
        all_results[outcome_var] = parsed

        del reg_df; gc.collect()

    # Save all results
    save_rows = []
    for outcome_var, parsed in all_results.items():
        for yr, v in sorted(parsed.items()):
            save_rows.append({
                "outcome": outcome_var,
                "year": yr,
                "coef": v["coef"],
                "se": v["se"],
                "pval": v["pval"]
            })
    pd.DataFrame(save_rows).to_csv(os.path.join(OUT, "profitability_results.csv"), index=False)

    # Summary table
    log(f"\n  Summary — post-2022 effects:")
    log(f"  {'Outcome':<20} {'2022':>10} {'2023':>10} {'2024':>10}")
    for outcome_var, parsed in all_results.items():
        vals = []
        for yr in [2022, 2023, 2024]:
            v = parsed.get(yr, {})
            coef = v.get("coef", 0)
            sig = "*" if v.get("pval", 1) < 0.05 else ""
            vals.append(f"{coef:+.4f}{sig}")
        log(f"  {outcome_var:<20} {vals[0]:>10} {vals[1]:>10} {vals[2]:>10}")

    log(f"\n  Stage 6 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    return all_results


# =============================================================================
# MAIN
# =============================================================================
def main():
    log("=" * 70)
    log("Phase 6: Pre-Writing Robustness Checks")
    log(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Memory at start: {mem_mb():.0f} MB")
    log("=" * 70)

    t_start = time.time()

    # Stage 1: Filed variable diagnosis (independent, no panel needed)
    stage1_filed_diagnosis()

    # Stage 2: Treatment group validation (independent)
    stage2_treatment_validation()

    # Build shared panel for Stages 3-6
    con = build_panel()

    # Stage 3: Placebo test (500 iterations)
    placebo_results = stage3_placebo(con, n_iter=500)

    # Stage 4: Within-industry test
    base_coefs, okved2_coefs = stage4_within_industry(con)

    # Stage 5: Size-interaction test
    size_base, size_large = stage5_size_interaction(con)

    # Stage 6: Cash and profitability
    profit_results = stage6_profitability(con)

    # ── Final Summary ─────────────────────────────────────────────────────
    log("\n" + "=" * 70)
    log("FINAL SUMMARY")
    log("=" * 70)

    log("\n  Stage 3 — Placebo Test:")
    log(f"    Real coefficient: {placebo_results['real_coef']:.4f}")
    log(f"    Placebo mean: {placebo_results['placebo_mean']:.4f} (SD: {placebo_results['placebo_std']:.4f})")
    log(f"    Empirical p-value: {placebo_results['empirical_p']:.4f}")

    log("\n  Stage 4 — Within-Industry Test (post-2022 avg):")
    base_avg = np.mean([v["coef"] for yr, v in base_coefs.items() if yr >= 2022])
    okved2_avg = np.mean([v["coef"] for yr, v in okved2_coefs.items() if yr >= 2022])
    log(f"    Baseline (firm + year FE): {base_avg:.4f}")
    log(f"    With OKVED2 × year FE:     {okved2_avg:.4f}")
    log(f"    Attenuation: {((okved2_avg - base_avg) / base_avg * 100):.1f}%" if abs(base_avg) > 0.001 else "")

    log("\n  Stage 5 — Size-Interaction Test (post-2022 avg):")
    base_avg5 = np.mean([v["coef"] for yr, v in size_base.items() if yr >= 2022])
    large_avg5 = np.mean([v["coef"] for yr, v in size_large.items() if yr >= 2022])
    log(f"    Small/medium firms (Q1-Q3): {base_avg5:.4f}")
    log(f"    Additional for large (Q4):  {large_avg5:.4f}")
    log(f"    Total for large:            {base_avg5 + large_avg5:.4f}")

    log("\n  Stage 6 — Profitability (post-2022 avg):")
    for var, parsed in profit_results.items():
        avg = np.mean([v["coef"] for yr, v in parsed.items() if yr >= 2022])
        log(f"    {var:<20}: {avg:+.4f}")

    con.close()
    elapsed = time.time() - t_start
    log(f"\n{'='*70}")
    log(f"ALL DONE in {elapsed/60:.1f} minutes.")
    log(f"Output in: {OUT}/")
    log(f"{'='*70}")


if __name__ == "__main__":
    main()
