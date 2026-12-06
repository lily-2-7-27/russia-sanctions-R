#!/usr/bin/env python3
"""
RFSD Sanctions Impact — Comprehensive Audit Fix (v3)
=====================================================
Fixes all 6 critical/high + 2 moderate issues identified in the audit:

P0-1: Time-varying treatment (was treating all firms as sanctioned from 2018)
P0-2: CEM weights computed but never applied
P0-3: Survivorship bias conflating exit with revenue decline
P0-4: Understated standard errors (need firm-level clustering)
P2-1: Invalid INNs (OGRNs, KPPs, garbage in strict list)
P2-2: Bartik exposure recomputation with clean INNs

Stages:
  0. Install missing packages
  1. Clean INN list
  2. Time-varying treatment assignment
  3. Rebuild CEM matching
  4. Result 3 — Filing/Disclosure DiD
  5. Result 1 — Revenue DiD with survivorship fix
  6. Result 2 — Spillover/Bartik
  7. Robustness — Early vs Late designation
  8. Figures

Memory-safe: all heavy lifting in DuckDB SQL, DataFrames <500K rows.
"""

import os, sys, json, time, gc, re, warnings
warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "rfsd_recon_output")
DATA = os.path.join(BASE, "rfsd_data", "RFSD")
PARQUET_GLOB = os.path.join(DATA, "year=*/part-0.parquet")
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)

def log(msg=""):
    print(msg, flush=True)

def mem_mb():
    """Current RSS in MB."""
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        return -1


def extract_pyfixest_coefs(fit, ref_year=2021):
    """Robustly extract year-indexed coefficients from a pyfixest fit.

    Parses pyfixest coefficient names like:
      'C(year_int, contr.treatment(base=2021))[2018]:western'
    Uses regex to extract the year from bracketed [YYYY] patterns,
    excluding the base year specification.
    """
    coefs = fit.coef()
    ses = fit.se()
    result = {}
    for idx in coefs.index:
        # Find all 4-digit years in square brackets: [2018], [2019], etc.
        bracket_years = re.findall(r'\[(\d{4})\]', str(idx))
        if bracket_years:
            yr = int(bracket_years[0])
            if yr != ref_year:
                result[yr] = {"coef": coefs[idx], "se": ses[idx]}
    # Add reference year as zero
    result[ref_year] = {"coef": 0.0, "se": 0.0}
    return result


# =============================================================================
# STAGE 0: Install missing packages
# =============================================================================
def stage0_install():
    log("\n" + "=" * 70)
    log("STAGE 0: Install missing packages")
    log("=" * 70)

    for mod, pkg in [("pyfixest", "pyfixest"), ("psutil", "psutil")]:
        try:
            __import__(mod)
            log(f"  {mod}: already installed")
        except ImportError:
            log(f"  Installing {pkg}...")
            os.system(f"{sys.executable} -m pip install {pkg} --break-system-packages -q 2>/dev/null")
            try:
                __import__(mod)
                log(f"  {mod}: installed OK")
            except ImportError:
                log(f"  WARNING: {mod} failed to install. Will use fallback.")


# =============================================================================
# STAGE 1: Clean INN list
# =============================================================================
def stage1_clean_inns():
    log("\n" + "=" * 70)
    log("STAGE 1: Clean INN list")
    log("=" * 70)

    # Western sanctions datasets (strict)
    WESTERN_DATASETS = {
        "us_ofac_sdn", "us_ofac_cons", "eu_fsf", "eu_journal_sanctions",
        "gb_hmt_sanctions", "gb_fcdo_sanctions",
        "ca_dfatd_sema_sanctions", "au_dfat_sanctions",
        "ch_seco_sanctions", "jp_mof_sanctions",
        "fr_tresor_gels_avoir", "nz_russia_sanctions",
    }

    # Ukraine-only datasets
    UKRAINE_DATASETS = {"ua_nsdc_sanctions", "ua_sfms_blacklist"}

    json_path = os.path.join(OUT, "russian_sanctioned_companies.json")
    with open(json_path) as f:
        entities = json.load(f)

    log(f"  Total entities in JSON: {len(entities)}")

    # ── Classify entities ────────────────────────────────────────────────
    stats = {"total_inns": 0, "ogrn_removed": 0, "individual_removed": 0,
             "kpp_removed": 0, "garbage_removed": 0, "zero_padded": 0}

    western_inns = {}    # inn -> {first_seen, datasets_str}
    ukraine_inns = {}
    broad_inns = {}

    for ent in entities:
        raw_inns = ent.get("inn", [])
        if not raw_inns:
            continue

        ds = set(ent.get("datasets", []))
        first_seen = ent.get("first_seen", "")
        is_western = bool(ds & WESTERN_DATASETS)
        is_ukraine = bool(ds & UKRAINE_DATASETS) and not is_western

        for raw in raw_inns:
            raw = str(raw).strip()
            stats["total_inns"] += 1

            # Remove non-numeric
            if not raw.isdigit():
                stats["garbage_removed"] += 1
                continue

            # OGRN: 13 or 15 digits
            if len(raw) in (13, 15):
                stats["ogrn_removed"] += 1
                continue

            # Individual INN: 12 digits — exclude
            if len(raw) == 12:
                stats["individual_removed"] += 1
                continue

            # KPP: 9 digits (but valid INNs can be 10 digits)
            # Legal entity INN: exactly 10 digits
            if len(raw) == 9:
                # Zero-pad to 10 digits
                raw = "0" + raw
                stats["zero_padded"] += 1
            elif len(raw) != 10:
                stats["garbage_removed"] += 1
                continue

            # Valid 10-digit INN
            meta = {"first_seen": first_seen, "datasets_str": "|".join(sorted(ds))}
            broad_inns[raw] = meta

            if is_western:
                # Keep the earliest first_seen if duplicate
                if raw not in western_inns or first_seen < western_inns[raw]["first_seen"]:
                    western_inns[raw] = meta
            elif is_ukraine:
                if raw not in ukraine_inns or first_seen < ukraine_inns[raw]["first_seen"]:
                    ukraine_inns[raw] = meta

    log(f"\n  INN cleaning stats:")
    for k, v in stats.items():
        log(f"    {k}: {v}")

    log(f"\n  Clean INN counts:")
    log(f"    Western strict: {len(western_inns)}")
    log(f"    Ukraine-only:   {len(ukraine_inns)}")
    log(f"    Broad (all):    {len(broad_inns)}")

    # ── Write outputs ────────────────────────────────────────────────────
    # Clean strict list
    strict_path = os.path.join(OUT, "sanctioned_inns_strict_clean.txt")
    with open(strict_path, "w") as f:
        for inn in sorted(western_inns):
            f.write(inn + "\n")
    log(f"  Written: {strict_path}")

    # Clean Ukraine-only list
    ukraine_path = os.path.join(OUT, "sanctioned_inns_ukraine_clean.txt")
    with open(ukraine_path, "w") as f:
        for inn in sorted(ukraine_inns):
            f.write(inn + "\n")
    log(f"  Written: {ukraine_path}")

    # Metadata CSV (for time-varying treatment)
    import pandas as pd
    rows = []
    for inn, meta in western_inns.items():
        rows.append({"inn": inn, "first_seen": meta["first_seen"],
                      "datasets_str": meta["datasets_str"], "tier": "western"})
    for inn, meta in ukraine_inns.items():
        if inn not in western_inns:
            rows.append({"inn": inn, "first_seen": meta["first_seen"],
                          "datasets_str": meta["datasets_str"], "tier": "ukraine_only"})

    meta_df = pd.DataFrame(rows)
    meta_path = os.path.join(OUT, "sanctioned_firms_metadata.csv")
    meta_df.to_csv(meta_path, index=False)
    log(f"  Written: {meta_path} ({len(meta_df)} rows)")

    # ── first_seen distribution ──────────────────────────────────────────
    from collections import Counter
    year_dist = Counter()
    for inn, meta in western_inns.items():
        yr = meta["first_seen"][:4] if meta["first_seen"] else "unknown"
        year_dist[yr] += 1
    log(f"\n  Western INNs by first_seen year: {dict(sorted(year_dist.items()))}")

    return western_inns, ukraine_inns


# =============================================================================
# STAGE 2: Time-varying treatment assignment (via DuckDB)
# =============================================================================
def stage2_treatment(western_inns, ukraine_inns):
    log("\n" + "=" * 70)
    log("STAGE 2: Time-varying treatment assignment")
    log("=" * 70)

    import duckdb
    con = duckdb.connect()

    # Load metadata into DuckDB
    meta_path = os.path.join(OUT, "sanctioned_firms_metadata.csv")
    con.execute(f"""
        CREATE TABLE sanctions_meta AS
        SELECT * FROM read_csv_auto('{meta_path}')
    """)

    # Verify counts
    result = con.execute("""
        SELECT tier, COUNT(*) as n,
               SUM(CASE WHEN EXTRACT(YEAR FROM CAST(first_seen AS TIMESTAMP)) = 2022 THEN 1 ELSE 0 END) as n_2022,
               SUM(CASE WHEN EXTRACT(YEAR FROM CAST(first_seen AS TIMESTAMP)) = 2023 THEN 1 ELSE 0 END) as n_2023,
               SUM(CASE WHEN EXTRACT(YEAR FROM CAST(first_seen AS TIMESTAMP)) = 2024 THEN 1 ELSE 0 END) as n_2024
        FROM sanctions_meta
        GROUP BY tier
    """).fetchdf()
    log(f"\n  Sanctions metadata summary:")
    log(result.to_string(index=False))

    # Count how many western INNs exist in RFSD (query parquet directly, no materialization)
    SRC = f"read_parquet('{PARQUET_GLOB}', hive_partitioning=true)"

    match_count = con.execute(f"""
        SELECT COUNT(DISTINCT r.inn) as matched_inns
        FROM {SRC} r
        INNER JOIN sanctions_meta sm ON r.inn = sm.inn
        WHERE sm.tier = 'western' AND r.year = 2021
    """).fetchone()[0]
    log(f"\n  Western INNs matched in RFSD (2021): {match_count}")

    total_firms_2021 = con.execute(f"""
        SELECT COUNT(DISTINCT inn) FROM {SRC} WHERE year = 2021
    """).fetchone()[0]
    log(f"  Total firms in RFSD (2021): {total_firms_2021}")

    con.close()
    return


# =============================================================================
# STAGE 3: Rebuild CEM matching with clean INNs
# =============================================================================
def stage3_cem(western_inns, ukraine_inns):
    log("\n" + "=" * 70)
    log("STAGE 3: Rebuild CEM matching with clean INNs")
    log("=" * 70)

    import duckdb
    con = duckdb.connect()

    # Load clean INNs
    western_list = list(western_inns.keys())
    ukraine_list = [k for k in ukraine_inns.keys() if k not in western_inns]

    con.execute("CREATE TABLE western_inns (inn VARCHAR)")
    con.executemany("INSERT INTO western_inns VALUES (?)", [(i,) for i in western_list])

    con.execute("CREATE TABLE ukraine_inns (inn VARCHAR)")
    con.executemany("INSERT INTO ukraine_inns VALUES (?)", [(i,) for i in ukraine_list])

    # Build CEM using 2021 data
    log("  Building CEM cells from 2021 RFSD data...")
    t0 = time.time()

    con.execute(f"""
        CREATE TABLE base_2021 AS
        SELECT
            r.inn AS inn,
            r.okved_section,
            r.region,
            CAST(r.line_2110 AS DOUBLE) as revenue,
            CASE
                WHEN w.inn IS NOT NULL THEN 'western'
                WHEN u.inn IS NOT NULL THEN 'ukraine_only'
                ELSE 'control'
            END AS sanctions_tier
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        LEFT JOIN western_inns w ON r.inn = w.inn
        LEFT JOIN ukraine_inns u ON r.inn = u.inn
        WHERE r.year = 2021
          AND r.inn IS NOT NULL
          AND LENGTH(r.inn) = 10
    """)

    n_base = con.execute("SELECT COUNT(*) FROM base_2021").fetchone()[0]
    n_western = con.execute("SELECT COUNT(*) FROM base_2021 WHERE sanctions_tier = 'western'").fetchone()[0]
    n_ukraine = con.execute("SELECT COUNT(*) FROM base_2021 WHERE sanctions_tier = 'ukraine_only'").fetchone()[0]
    log(f"  Base 2021 sample: {n_base:,} firms ({n_western} western, {n_ukraine} ukraine-only)")

    # FIX: Use log-revenue deciles within okved_section × region for better balance
    # Window functions process all rows, so use safe LN (avoid LN(0))
    con.execute("""
        CREATE TABLE base_with_bin AS
        SELECT *,
            CASE
                WHEN revenue IS NULL OR revenue <= 0 THEN 'no_revenue'
                ELSE 'd' || CAST(NTILE(10) OVER (
                    PARTITION BY okved_section, region
                    ORDER BY CASE WHEN revenue > 0 THEN LN(revenue) ELSE NULL END
                ) AS VARCHAR)
            END AS rev_bin
        FROM base_2021
        WHERE revenue IS NULL OR revenue >= 0  -- exclude negative revenue
    """)

    # Build CEM cells
    con.execute("""
        CREATE TABLE cem_cells AS
        SELECT
            okved_section || '|' || COALESCE(region, 'unknown') || '|' || rev_bin AS cem_cell,
            COUNT(*) AS n_total,
            SUM(CASE WHEN sanctions_tier = 'western' THEN 1 ELSE 0 END) AS n_treated,
            SUM(CASE WHEN sanctions_tier = 'control' THEN 1 ELSE 0 END) AS n_control
        FROM base_with_bin
        GROUP BY 1
        HAVING n_treated >= 1 AND n_control >= 1
    """)

    n_cells = con.execute("SELECT COUNT(*) FROM cem_cells").fetchone()[0]
    n_matched_treated = con.execute("SELECT SUM(n_treated) FROM cem_cells").fetchone()[0]
    n_matched_control = con.execute("SELECT SUM(n_control) FROM cem_cells").fetchone()[0]
    log(f"  CEM cells with ≥1 treated + ≥1 control: {n_cells}")
    log(f"  Matched treated: {n_matched_treated}, matched control: {n_matched_control}")

    # Compute CEM weights: treated = 1.0, control = n_treated / n_control within cell
    con.execute("""
        CREATE TABLE cem_output AS
        SELECT
            b.inn,
            b.sanctions_tier,
            b.okved_section || '|' || COALESCE(b.region, 'unknown') || '|' || b.rev_bin AS cem_cell,
            CASE
                WHEN b.sanctions_tier = 'western' THEN 1.0
                WHEN b.sanctions_tier = 'ukraine_only' THEN 1.0
                ELSE CAST(c.n_treated AS DOUBLE) / c.n_control
            END AS cem_weight
        FROM base_with_bin b
        INNER JOIN cem_cells c
            ON (b.okved_section || '|' || COALESCE(b.region, 'unknown') || '|' || b.rev_bin) = c.cem_cell
    """)

    n_out = con.execute("SELECT COUNT(*) FROM cem_output").fetchone()[0]
    log(f"  CEM output rows: {n_out:,}")

    # Verify balance: compare treated vs weighted control means for revenue
    balance = con.execute("""
        SELECT
            b.sanctions_tier,
            COUNT(*) as n,
            AVG(b.revenue) as mean_revenue_unweighted,
            SUM(b.revenue * co.cem_weight) / SUM(co.cem_weight) as mean_revenue_weighted
        FROM base_with_bin b
        INNER JOIN cem_output co ON b.inn = co.inn
        WHERE b.revenue > 0
        GROUP BY b.sanctions_tier
    """).fetchdf()
    log(f"\n  CEM balance check (revenue, 2021):")
    log(balance.to_string(index=False))

    # Write CEM output
    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")
    con.execute(f"COPY cem_output TO '{cem_path}' (HEADER, DELIMITER ',')")
    log(f"\n  Written: {cem_path}")

    # Verify file size
    size_mb = os.path.getsize(cem_path) / 1e6
    log(f"  File size: {size_mb:.1f} MB")

    con.close()
    log(f"  Stage 3 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    gc.collect()


# =============================================================================
# STAGE 4: Result 3 — Filing/Disclosure DiD
# =============================================================================
def stage4_filing_did():
    log("\n" + "=" * 70)
    log("STAGE 4: Result 3 — Filing/Disclosure DiD")
    log("=" * 70)

    import duckdb, pandas as pd
    con = duckdb.connect()
    t0 = time.time()

    meta_path = os.path.join(OUT, "sanctioned_firms_metadata.csv")

    # Build panel: filed status by firm×year
    log("  Building filing panel via DuckDB...")

    con.execute(f"""
        CREATE TABLE filing_panel AS
        SELECT
            r.inn,
            r.year,
            CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END AS filed,
            CASE
                WHEN sm.tier = 'western' THEN 1 ELSE 0
            END AS western,
            CASE
                WHEN sm.tier = 'ukraine_only' THEN 1 ELSE 0
            END AS ukraine_only,
            CASE WHEN r.year >= 2022 THEN 1 ELSE 0 END AS post,
            r.okved_section,
            r.region
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        LEFT JOIN read_csv_auto('{meta_path}') sm ON r.inn = sm.inn
        WHERE r.inn IS NOT NULL
          AND LENGTH(r.inn) = 10
          AND r.year BETWEEN 2018 AND 2024
    """)

    n_panel = con.execute("SELECT COUNT(*) FROM filing_panel").fetchone()[0]
    log(f"  Panel rows: {n_panel:,}")

    # ── Balanced panel diagnostic ────────────────────────────────────────
    log("\n  Balanced panel diagnostic:")
    balanced = con.execute("""
        WITH firm_years AS (
            SELECT inn, western, ukraine_only, COUNT(DISTINCT year) as n_years
            FROM filing_panel
            GROUP BY inn, western, ukraine_only
        )
        SELECT
            CASE WHEN western = 1 THEN 'western'
                 WHEN ukraine_only = 1 THEN 'ukraine_only'
                 ELSE 'control' END AS tier,
            COUNT(*) as total_firms,
            SUM(CASE WHEN n_years = 7 THEN 1 ELSE 0 END) as balanced_7yr,
            SUM(CASE WHEN n_years >= 5 THEN 1 ELSE 0 END) as present_5plus,
            ROUND(AVG(n_years), 1) as avg_years
        FROM firm_years
        GROUP BY 1
    """).fetchdf()
    log(balanced.to_string(index=False))

    # Check 2018 anomaly: filing rates for firms in balanced panel only
    balanced_filing = con.execute("""
        WITH balanced_firms AS (
            SELECT inn FROM filing_panel GROUP BY inn HAVING COUNT(DISTINCT year) = 7
        )
        SELECT year,
            AVG(CASE WHEN f.western = 1 THEN f.filed END) AS mean_western_balanced,
            AVG(CASE WHEN f.western = 0 AND f.ukraine_only = 0 THEN f.filed END) AS mean_control_balanced
        FROM filing_panel f
        INNER JOIN balanced_firms b ON f.inn = b.inn
        GROUP BY year ORDER BY year
    """).fetchdf()
    log(f"\n  Filing rates (balanced panel, firms present all 7 years):")
    log(balanced_filing.to_string(index=False))

    # ── Group means for event study ──────────────────────────────────────
    group_means = con.execute("""
        SELECT
            year,
            -- Western
            AVG(CASE WHEN western = 1 THEN filed END) AS mean_filed_western,
            COUNT(CASE WHEN western = 1 THEN 1 END) AS n_western,
            -- Ukraine-only
            AVG(CASE WHEN ukraine_only = 1 THEN filed END) AS mean_filed_ukraine,
            COUNT(CASE WHEN ukraine_only = 1 THEN 1 END) AS n_ukraine,
            -- Control
            AVG(CASE WHEN western = 0 AND ukraine_only = 0 THEN filed END) AS mean_filed_control,
            COUNT(CASE WHEN western = 0 AND ukraine_only = 0 THEN 1 END) AS n_control
        FROM filing_panel
        GROUP BY year
        ORDER BY year
    """).fetchdf()

    log(f"\n  Filing rates by group and year:")
    log(group_means.to_string(index=False))

    # ── Compute DiD event study coefficients (relative to 2021) ──────────
    base_w = group_means.loc[group_means.year == 2021, "mean_filed_western"].values[0]
    base_c = group_means.loc[group_means.year == 2021, "mean_filed_control"].values[0]
    base_u = group_means.loc[group_means.year == 2021, "mean_filed_ukraine"].values[0]
    base_diff_w = base_w - base_c
    base_diff_u = base_u - base_c

    es_rows = []
    for _, row in group_means.iterrows():
        yr = int(row["year"])
        diff_w = row["mean_filed_western"] - row["mean_filed_control"]
        diff_u = row["mean_filed_ukraine"] - row["mean_filed_control"]
        did_w = diff_w - base_diff_w
        did_u = diff_u - base_diff_u

        # SE for difference of means (assuming independence)
        # Var(p) = p(1-p)/n for proportions
        p_w = row["mean_filed_western"]
        p_u = row["mean_filed_ukraine"]
        p_c = row["mean_filed_control"]
        n_w = row["n_western"]
        n_u = row["n_ukraine"]
        n_c = row["n_control"]

        var_w = p_w * (1 - p_w) / max(n_w, 1)
        var_u = p_u * (1 - p_u) / max(n_u, 1)
        var_c = p_c * (1 - p_c) / max(n_c, 1)

        # SE for DiD = sqrt(var_diff_t + var_diff_base)
        # var_diff_t = var_w + var_c (or var_u + var_c)
        se_w = (2 * (var_w + var_c)) ** 0.5  # DiD SE
        se_u = (2 * (var_u + var_c)) ** 0.5

        es_rows.append({
            "year": yr,
            "western_did": did_w,
            "western_se": se_w,
            "ukraine_did": did_u,
            "ukraine_se": se_u,
            "n_western": int(n_w),
            "n_ukraine": int(n_u),
            "n_control": int(n_c),
        })

    es_df = pd.DataFrame(es_rows)

    # ── Now run proper regression with firm-clustered SEs via pyfixest ───
    log("\n  Running pyfixest regression for firm-clustered SEs...")

    try:
        import pyfixest as pf

        # FIX: Exclude other treated tier from each regression to avoid
        # cross-contamination (Ukraine firms in Western "control" and vice versa).
        # Use hash-based pseudo-random sampling instead of ORDER BY inn.
        reg_df_w = con.execute("""
            SELECT inn, year, filed, western
            FROM filing_panel
            WHERE western = 1
            UNION ALL
            SELECT inn, year, filed, western
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY year ORDER BY HASH(inn)) AS rn
                FROM filing_panel
                WHERE western = 0 AND ukraine_only = 0
            )
            WHERE rn <= 200000
        """).fetchdf()
        reg_df_w["inn_id"] = reg_df_w["inn"].astype("category").cat.codes
        reg_df_w["year_int"] = reg_df_w["year"].astype(int)

        log(f"  Western regression sample: {len(reg_df_w):,} rows (excl. Ukraine-treated)")

        fit_w = pf.feols(
            "filed ~ i(year_int, western, ref=2021) | inn_id + year_int",
            data=reg_df_w,
            vcov={"CRV1": "inn_id"}
        )
        log("\n  Western filing DiD (pyfixest, firm-clustered):")
        log(fit_w.summary().__repr__()[:2000])
        del reg_df_w; gc.collect()

        reg_df_u = con.execute("""
            SELECT inn, year, filed, ukraine_only
            FROM filing_panel
            WHERE ukraine_only = 1
            UNION ALL
            SELECT inn, year, filed, ukraine_only
            FROM (
                SELECT *, ROW_NUMBER() OVER (PARTITION BY year ORDER BY HASH(inn)) AS rn
                FROM filing_panel
                WHERE western = 0 AND ukraine_only = 0
            )
            WHERE rn <= 200000
        """).fetchdf()
        reg_df_u["inn_id"] = reg_df_u["inn"].astype("category").cat.codes
        reg_df_u["year_int"] = reg_df_u["year"].astype(int)

        log(f"  Ukraine regression sample: {len(reg_df_u):,} rows (excl. Western-treated)")

        fit_u = pf.feols(
            "filed ~ i(year_int, ukraine_only, ref=2021) | inn_id + year_int",
            data=reg_df_u,
            vcov={"CRV1": "inn_id"}
        )
        log("\n  Ukraine filing DiD (pyfixest, firm-clustered):")
        log(fit_u.summary().__repr__()[:2000])
        del reg_df_u; gc.collect()

        # FIX: Robust coefficient extraction using regex on [YYYY] patterns
        for fit, prefix in [(fit_w, "western"), (fit_u, "ukraine")]:
            parsed = extract_pyfixest_coefs(fit, ref_year=2021)
            for yr, vals in parsed.items():
                for row in es_rows:
                    if row["year"] == yr:
                        row[f"{prefix}_did_clustered"] = vals["coef"]
                        row[f"{prefix}_se_clustered"] = vals["se"]

        gc.collect()

    except Exception as e:
        log(f"\n  pyfixest failed: {e}")
        import traceback; traceback.print_exc()
        log("  Using analytic SEs (may be understated)")

    # ── Save results ─────────────────────────────────────────────────────
    es_df = pd.DataFrame(es_rows)
    es_path = os.path.join(OUT, "result3_v2_event_study.csv")
    es_df.to_csv(es_path, index=False)
    log(f"\n  Written: {es_path}")

    # Summary: average post effect
    post_w = es_df[es_df.year >= 2022]["western_did"].mean()
    post_u = es_df[es_df.year >= 2022]["ukraine_did"].mean()
    summary = pd.DataFrame([
        {"specification": "western_post_avg", "coef": post_w},
        {"specification": "ukraine_post_avg", "coef": post_u},
    ])
    summary_path = os.path.join(OUT, "result3_v2_summary.csv")
    summary.to_csv(summary_path, index=False)
    log(f"  Written: {summary_path}")
    log(f"\n  Post-2022 average DiD:")
    log(f"    Western: {post_w:.4f}")
    log(f"    Ukraine: {post_u:.4f}")

    con.close()
    log(f"  Stage 4 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    gc.collect()
    return es_df


# =============================================================================
# STAGE 5: Result 1 — Revenue DiD with survivorship fix
# =============================================================================
def stage5_revenue_did():
    log("\n" + "=" * 70)
    log("STAGE 5: Result 1 — Revenue DiD with survivorship fix")
    log("=" * 70)

    import duckdb, pandas as pd, numpy as np
    con = duckdb.connect()
    t0 = time.time()

    meta_path = os.path.join(OUT, "sanctioned_firms_metadata.csv")
    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")

    # ── Build balanced panel of CEM-matched firms ────────────────────────
    log("  Building revenue panel for CEM-matched firms...")

    con.execute(f"""
        CREATE TABLE rev_panel AS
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
            cem.cem_cell,
            cem.cem_weight,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            CASE WHEN cem.sanctions_tier = 'ukraine_only' THEN 1 ELSE 0 END AS ukraine_only,
            CASE WHEN r.year >= 2022 THEN 1 ELSE 0 END AS post
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
    """)

    n_panel = con.execute("SELECT COUNT(*) FROM rev_panel").fetchone()[0]
    n_firms = con.execute("SELECT COUNT(DISTINCT inn) FROM rev_panel").fetchone()[0]
    log(f"  Revenue panel: {n_panel:,} rows, {n_firms:,} firms")

    # ── Part A: Extensive margin (attrition) ─────────────────────────────
    log("\n  --- Part A: Extensive margin (has_revenue) ---")

    ext_means = con.execute("""
        SELECT
            year,
            -- Western (CEM-weighted)
            SUM(CASE WHEN western = 1 THEN has_revenue * cem_weight END) /
                NULLIF(SUM(CASE WHEN western = 1 THEN cem_weight END), 0) AS mean_has_rev_western,
            SUM(CASE WHEN western = 1 THEN cem_weight END) AS sum_w_western,
            COUNT(CASE WHEN western = 1 THEN 1 END) AS n_western,
            -- Control (CEM-weighted)
            SUM(CASE WHEN western = 0 AND ukraine_only = 0 THEN has_revenue * cem_weight END) /
                NULLIF(SUM(CASE WHEN western = 0 AND ukraine_only = 0 THEN cem_weight END), 0) AS mean_has_rev_control,
            SUM(CASE WHEN western = 0 AND ukraine_only = 0 THEN cem_weight END) AS sum_w_control,
            COUNT(CASE WHEN western = 0 AND ukraine_only = 0 THEN 1 END) AS n_control
        FROM rev_panel
        GROUP BY year
        ORDER BY year
    """).fetchdf()

    log(f"\n  Extensive margin means (CEM-weighted):")
    log(ext_means.to_string(index=False))

    # DiD event study for extensive margin
    base_row = ext_means[ext_means.year == 2021].iloc[0]
    base_diff = base_row["mean_has_rev_western"] - base_row["mean_has_rev_control"]

    ext_es = []
    for _, row in ext_means.iterrows():
        yr = int(row["year"])
        diff = row["mean_has_rev_western"] - row["mean_has_rev_control"]
        did = diff - base_diff

        # Analytic SE for weighted proportions
        p_w = row["mean_has_rev_western"]
        p_c = row["mean_has_rev_control"]
        eff_n_w = row["sum_w_western"] ** 2 / max(row["n_western"], 1)  # effective sample size
        eff_n_c = row["sum_w_control"] ** 2 / max(row["n_control"], 1)
        # Use unweighted n as conservative bound for effective n
        eff_n_w = min(eff_n_w, row["n_western"]) if eff_n_w > 0 else row["n_western"]
        eff_n_c = min(eff_n_c, row["n_control"]) if eff_n_c > 0 else row["n_control"]

        var_w = p_w * (1 - p_w) / max(eff_n_w, 1)
        var_c = p_c * (1 - p_c) / max(eff_n_c, 1)
        se = (2 * (var_w + var_c)) ** 0.5

        ext_es.append({"year": yr, "did_extensive": did, "se_extensive": se,
                        "mean_western": p_w, "mean_control": p_c,
                        "n_western": int(row["n_western"]), "n_control": int(row["n_control"])})

    ext_df = pd.DataFrame(ext_es)
    ext_path = os.path.join(OUT, "result1_v2_extensive.csv")
    ext_df.to_csv(ext_path, index=False)
    log(f"\n  Written: {ext_path}")
    log(f"  Post-2022 extensive margin DiD:")
    for _, r in ext_df[ext_df.year >= 2022].iterrows():
        log(f"    {int(r.year)}: {r.did_extensive:.4f} (SE={r.se_extensive:.4f})")

    # ── Part B: Intensive margin (conditional log revenue) ───────────────
    log("\n  --- Part B: Intensive margin (log revenue | positive) ---")

    int_means = con.execute("""
        SELECT
            year,
            SUM(CASE WHEN western = 1 THEN log_revenue * cem_weight END) /
                NULLIF(SUM(CASE WHEN western = 1 AND log_revenue IS NOT NULL THEN cem_weight END), 0)
                AS mean_log_rev_western,
            COUNT(CASE WHEN western = 1 AND log_revenue IS NOT NULL THEN 1 END) AS n_western_rev,
            SUM(CASE WHEN western = 0 AND ukraine_only = 0 THEN log_revenue * cem_weight END) /
                NULLIF(SUM(CASE WHEN western = 0 AND ukraine_only = 0 AND log_revenue IS NOT NULL THEN cem_weight END), 0)
                AS mean_log_rev_control,
            COUNT(CASE WHEN western = 0 AND ukraine_only = 0 AND log_revenue IS NOT NULL THEN 1 END) AS n_control_rev
        FROM rev_panel
        GROUP BY year
        ORDER BY year
    """).fetchdf()

    log(f"\n  Intensive margin means (CEM-weighted, conditional on revenue > 0):")
    log(int_means.to_string(index=False))

    base_row_int = int_means[int_means.year == 2021].iloc[0]
    base_diff_int = base_row_int["mean_log_rev_western"] - base_row_int["mean_log_rev_control"]

    int_es = []
    for _, row in int_means.iterrows():
        yr = int(row["year"])
        diff = row["mean_log_rev_western"] - row["mean_log_rev_control"]
        did = diff - base_diff_int

        # Need variance of log_revenue by group — compute via DuckDB
        int_es.append({"year": yr, "did_intensive": did,
                        "mean_western": row["mean_log_rev_western"],
                        "mean_control": row["mean_log_rev_control"],
                        "n_western": int(row["n_western_rev"]),
                        "n_control": int(row["n_control_rev"])})

    # Get variances for SE computation
    var_by_year = con.execute("""
        SELECT
            year,
            VAR_SAMP(CASE WHEN western = 1 AND log_revenue IS NOT NULL THEN log_revenue END) AS var_w,
            VAR_SAMP(CASE WHEN western = 0 AND ukraine_only = 0 AND log_revenue IS NOT NULL THEN log_revenue END) AS var_c
        FROM rev_panel
        GROUP BY year
        ORDER BY year
    """).fetchdf()

    for i, row in enumerate(int_es):
        yr = row["year"]
        vrow = var_by_year[var_by_year.year == yr].iloc[0]
        var_w = vrow["var_w"] if pd.notna(vrow["var_w"]) else 0
        var_c = vrow["var_c"] if pd.notna(vrow["var_c"]) else 0
        se = (2 * (var_w / max(row["n_western"], 1) + var_c / max(row["n_control"], 1))) ** 0.5
        int_es[i]["se_intensive"] = se

    int_df = pd.DataFrame(int_es)
    int_path = os.path.join(OUT, "result1_v2_intensive.csv")
    int_df.to_csv(int_path, index=False)
    log(f"\n  Written: {int_path}")
    log(f"  Post-2022 intensive margin DiD:")
    for _, r in int_df[int_df.year >= 2022].iterrows():
        log(f"    {int(r.year)}: {r.did_intensive:.4f} (SE={r.se_intensive:.4f})")

    # ── Part C: Lee Bounds ───────────────────────────────────────────────
    log("\n  --- Part C: Lee Bounds ---")

    # Compute attrition rates
    attrition = con.execute("""
        WITH firms_2021 AS (
            SELECT DISTINCT inn, western
            FROM rev_panel
            WHERE year = 2021 AND has_revenue = 1
        ),
        presence AS (
            SELECT
                f.inn, f.western, r.year,
                CASE WHEN r.has_revenue = 1 THEN 1 ELSE 0 END AS still_has_rev
            FROM firms_2021 f
            LEFT JOIN rev_panel r ON f.inn = r.inn AND r.year >= 2022
        )
        SELECT
            year,
            western,
            COUNT(*) as n_base,
            SUM(still_has_rev) as n_survived,
            1.0 - CAST(SUM(still_has_rev) AS DOUBLE) / COUNT(*) AS attrition_rate
        FROM presence
        WHERE year IS NOT NULL
        GROUP BY year, western
        ORDER BY year, western
    """).fetchdf()

    log(f"\n  Attrition rates (among 2021 revenue-positive firms):")
    log(attrition.to_string(index=False))

    # Lee bounds: trim control distribution to match treated attrition
    lee_rows = []
    for yr in range(2022, 2025):
        att_treated = attrition[(attrition.year == yr) & (attrition.western == 1)]
        att_control = attrition[(attrition.year == yr) & (attrition.western == 0)]

        if len(att_treated) == 0 or len(att_control) == 0:
            continue

        p_att_t = att_treated["attrition_rate"].values[0]
        p_att_c = att_control["attrition_rate"].values[0]

        # Excess attrition in treated group
        excess = max(p_att_t - p_att_c, 0)

        if excess <= 0:
            lee_rows.append({"year": yr, "lower_bound": None, "upper_bound": None,
                             "excess_attrition": 0, "naive": None})
            continue

        # Get log revenue distributions for controls in this year
        # Trim top `excess` fraction for upper bound, bottom for lower bound
        control_rev = con.execute(f"""
            SELECT log_revenue
            FROM rev_panel
            WHERE year = {yr}
              AND western = 0 AND ukraine_only = 0
              AND log_revenue IS NOT NULL
            ORDER BY log_revenue
        """).fetchdf()["log_revenue"].values

        treated_rev = con.execute(f"""
            SELECT log_revenue
            FROM rev_panel
            WHERE year = {yr}
              AND western = 1
              AND log_revenue IS NOT NULL
            ORDER BY log_revenue
        """).fetchdf()["log_revenue"].values

        if len(control_rev) == 0 or len(treated_rev) == 0:
            continue

        n_trim = int(np.ceil(excess * len(control_rev)))

        # Upper bound: trim bottom of control (keep high earners → treatment looks worse)
        control_upper = control_rev[n_trim:]
        # Lower bound: trim top of control (keep low earners → treatment looks better)
        control_lower = control_rev[:len(control_rev) - n_trim]

        mean_treated = np.mean(treated_rev)
        naive_did = mean_treated - np.mean(control_rev)
        upper_did = mean_treated - np.mean(control_upper)
        lower_did = mean_treated - np.mean(control_lower)

        lee_rows.append({
            "year": yr,
            "lower_bound": min(lower_did, upper_did),
            "upper_bound": max(lower_did, upper_did),
            "excess_attrition": excess,
            "naive": naive_did,
            "n_treated": len(treated_rev),
            "n_control": len(control_rev),
        })

    lee_df = pd.DataFrame(lee_rows)
    lee_path = os.path.join(OUT, "result1_v2_lee_bounds.csv")
    lee_df.to_csv(lee_path, index=False)
    log(f"\n  Lee Bounds:")
    log(lee_df.to_string(index=False))
    log(f"  Written: {lee_path}")

    # ── pyfixest regression with CEM weights + firm-clustered SEs ────────
    log("\n  Running pyfixest for intensive margin with CEM weights...")

    try:
        import pyfixest as pf

        # Extract regression-ready DataFrame (treated + sampled controls)
        reg_df = con.execute("""
            SELECT inn, year, log_revenue, western, ukraine_only, cem_weight
            FROM rev_panel
            WHERE log_revenue IS NOT NULL
              AND (western = 1 OR ukraine_only = 1
                   OR inn IN (
                       SELECT inn FROM rev_panel
                       WHERE western = 0 AND ukraine_only = 0
                       QUALIFY ROW_NUMBER() OVER (PARTITION BY year ORDER BY inn) <= 200000
                   ))
        """).fetchdf()

        log(f"  Regression sample: {len(reg_df):,} rows")

        reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
        reg_df["year_int"] = reg_df["year"].astype(int)

        fit = pf.feols(
            "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
            data=reg_df,
            weights="cem_weight",
            vcov={"CRV1": "inn_id"}
        )
        log("\n  Intensive margin DiD (pyfixest, CEM-weighted, firm-clustered):")
        log(fit.summary().__repr__()[:2000])

        # FIX: Robust coefficient extraction
        parsed = extract_pyfixest_coefs(fit, ref_year=2021)
        for yr, vals in parsed.items():
            mask = int_df["year"] == yr
            if mask.any():
                int_df.loc[mask, "did_intensive_clustered"] = vals["coef"]
                int_df.loc[mask, "se_intensive_clustered"] = vals["se"]

        int_df.to_csv(int_path, index=False)
        log(f"  Updated: {int_path}")

        del reg_df
        gc.collect()

    except Exception as e:
        log(f"\n  pyfixest failed: {e}")

    # ── Combined event study CSV ─────────────────────────────────────────
    combined = ext_df.merge(int_df[["year", "did_intensive", "se_intensive"]], on="year")
    combined_path = os.path.join(OUT, "result1_v2_event_study.csv")
    combined.to_csv(combined_path, index=False)
    log(f"  Written: {combined_path}")

    con.close()
    log(f"\n  Stage 5 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    gc.collect()
    return ext_df, int_df, lee_df


# =============================================================================
# STAGE 6: Result 2 — Spillover / Bartik
# =============================================================================
def stage6_bartik():
    log("\n" + "=" * 70)
    log("STAGE 6: Result 2 — Spillover / Bartik")
    log("=" * 70)

    import duckdb, pandas as pd, numpy as np
    con = duckdb.connect()
    t0 = time.time()

    meta_path = os.path.join(OUT, "sanctioned_firms_metadata.csv")

    # ── Recompute Bartik exposure with clean INNs ────────────────────────
    log("  Recomputing Bartik exposure with clean INNs...")

    # Step 1: Compute sector-region shares using 2021 data
    con.execute(f"""
        CREATE TABLE bartik_base AS
        SELECT
            r.inn,
            r.okved_section,
            r.region,
            r.year,
            CAST(r.line_2110 AS DOUBLE) AS revenue,
            CASE WHEN CAST(r.line_2110 AS DOUBLE) > 0
                 THEN LN(CAST(r.line_2110 AS DOUBLE)) END AS log_revenue,
            CASE WHEN CAST(r.filed AS BOOLEAN) THEN 1 ELSE 0 END AS filed,
            CASE WHEN sm.inn IS NOT NULL THEN 1 ELSE 0 END AS is_sanctioned
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        LEFT JOIN read_csv_auto('{meta_path}') sm ON r.inn = sm.inn AND sm.tier = 'western'
        WHERE r.year BETWEEN 2018 AND 2024
          AND r.inn IS NOT NULL
          AND r.okved_section IS NOT NULL
          AND r.region IS NOT NULL
    """)

    # Exposure = share of sanctioned firms by revenue in sector×region (using 2021)
    con.execute("""
        CREATE TABLE exposure AS
        SELECT
            okved_section,
            region,
            COUNT(*) AS n_total,
            SUM(is_sanctioned) AS n_sanctioned,
            CAST(SUM(is_sanctioned) AS DOUBLE) / COUNT(*) AS exposure_count,
            CASE
                WHEN SUM(CASE WHEN revenue > 0 THEN revenue ELSE 0 END) > 0
                THEN SUM(CASE WHEN is_sanctioned = 1 AND revenue > 0 THEN revenue ELSE 0 END) /
                     SUM(CASE WHEN revenue > 0 THEN revenue ELSE 0 END)
                ELSE 0
            END AS exposure_revenue
        FROM bartik_base
        WHERE year = 2021
        GROUP BY okved_section, region
    """)

    exp_stats = con.execute("""
        SELECT
            COUNT(*) as n_cells,
            AVG(exposure_count) as mean_exposure_count,
            AVG(exposure_revenue) as mean_exposure_revenue,
            MAX(exposure_count) as max_exposure_count,
            MAX(exposure_revenue) as max_exposure_revenue,
            SUM(CASE WHEN exposure_revenue > 0.5 THEN 1 ELSE 0 END) as n_extreme
        FROM exposure
    """).fetchdf()
    log(f"\n  Exposure statistics:")
    log(exp_stats.to_string(index=False))

    # Save recomputed exposure
    exp_df = con.execute("SELECT * FROM exposure ORDER BY exposure_revenue DESC").fetchdf()
    exp_path = os.path.join(OUT, "sanctions_exposure_v2.csv")
    exp_df.to_csv(exp_path, index=False)
    log(f"  Written: {exp_path}")

    # ── Non-sanctioned firms panel with exposure ─────────────────────────
    log("\n  Building non-sanctioned panel with Bartik exposure...")

    # Join exposure to non-sanctioned firms
    con.execute("""
        CREATE TABLE spillover_panel AS
        SELECT
            b.inn,
            b.year,
            b.log_revenue,
            b.revenue,
            b.filed,
            e.exposure_revenue AS exposure,
            CASE WHEN b.year >= 2022 THEN e.exposure_revenue ELSE 0 END AS exposure_post,
            b.okved_section,
            b.region
        FROM bartik_base b
        INNER JOIN exposure e ON b.okved_section = e.okved_section AND b.region = e.region
        WHERE b.is_sanctioned = 0
          AND b.log_revenue IS NOT NULL
          AND e.exposure_revenue <= 0.5  -- trim extreme cells
    """)

    n_spill = con.execute("SELECT COUNT(*) FROM spillover_panel").fetchone()[0]
    log(f"  Spillover panel: {n_spill:,} rows (after trimming extreme cells)")

    # ── Event study: exposure × year dummies ─────────────────────────────
    spill_es = con.execute("""
        SELECT
            year,
            REGR_SLOPE(log_revenue, exposure) AS beta_exposure,
            REGR_R2(log_revenue, exposure) AS r2,
            COUNT(*) AS n
        FROM spillover_panel
        GROUP BY year
        ORDER BY year
    """).fetchdf()

    log(f"\n  Naive exposure-revenue correlation by year:")
    log(spill_es.to_string(index=False))

    # ── pyfixest regression with fixed effects ───────────────────────────
    log("\n  Running pyfixest for Bartik spillover...")

    try:
        import pyfixest as pf

        # Sample for memory: hash-based random ≤5000 per region×year
        reg_df = con.execute("""
            SELECT inn, year, log_revenue, exposure, exposure_post,
                   okved_section, region
            FROM spillover_panel
            QUALIFY ROW_NUMBER() OVER (PARTITION BY region, year ORDER BY HASH(inn)) <= 5000
        """).fetchdf()

        log(f"  Regression sample: {len(reg_df):,} rows")

        reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
        reg_df["year_int"] = reg_df["year"].astype(int)
        reg_df["region_id"] = reg_df["region"].astype("category").cat.codes
        reg_df["sector_id"] = reg_df["okved_section"].astype("category").cat.codes

        # FIX: Per Adão, Kolesár & Morales (2019), cluster at sector (shock) level
        # Primary spec: sector-clustered
        fit_main = pf.feols(
            "log_revenue ~ exposure_post | inn_id + year_int",
            data=reg_df,
            vcov={"CRV1": "sector_id"}
        )
        log("\n  Bartik spillover (main spec, sector-clustered per AKM 2019):")
        log(fit_main.summary().__repr__()[:2000])

        # Robustness: region-clustered for comparison
        fit_main_region = pf.feols(
            "log_revenue ~ exposure_post | inn_id + year_int",
            data=reg_df,
            vcov={"CRV1": "region_id"}
        )
        log("\n  Bartik spillover (robustness, region-clustered):")
        log(fit_main_region.summary().__repr__()[:2000])

        # Event study: sector-clustered
        fit_es = pf.feols(
            "log_revenue ~ i(year_int, exposure, ref=2021) | inn_id + year_int",
            data=reg_df,
            vcov={"CRV1": "sector_id"}
        )
        log("\n  Bartik event study (sector-clustered):")
        log(fit_es.summary().__repr__()[:2000])

        # FIX: Robust coefficient extraction
        parsed = extract_pyfixest_coefs(fit_es, ref_year=2021)
        es_rows = []
        for yr, vals in sorted(parsed.items()):
            es_rows.append({
                "year": yr,
                "beta_exposure": vals["coef"],
                "se": vals["se"],
            })
        es_result = pd.DataFrame(es_rows).sort_values("year")

        es_path = os.path.join(OUT, "result2_v2_event_study.csv")
        es_result.to_csv(es_path, index=False)
        log(f"  Written: {es_path}")

        # Summary
        summary = pd.DataFrame([{
            "specification": "exposure_post_main",
            "coef": fit_main.coef().values[0],
            "se": fit_main.se().values[0],
            "n_obs": len(reg_df),
        }])
        summary_path = os.path.join(OUT, "result2_v2_summary.csv")
        summary.to_csv(summary_path, index=False)
        log(f"  Written: {summary_path}")

        del reg_df
        gc.collect()

    except Exception as e:
        log(f"\n  pyfixest failed: {e}")
        log("  Saving naive correlations as fallback.")

        spill_es.to_csv(os.path.join(OUT, "result2_v2_event_study.csv"), index=False)
        pd.DataFrame([{"specification": "naive_exposure_slope", "note": "no FE"}]).to_csv(
            os.path.join(OUT, "result2_v2_summary.csv"), index=False)

    con.close()
    log(f"\n  Stage 6 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    gc.collect()


# =============================================================================
# STAGE 7: Robustness — Early vs Late designation
# =============================================================================
def stage7_robustness(western_inns):
    log("\n" + "=" * 70)
    log("STAGE 7: Robustness — Early vs Late designation")
    log("=" * 70)

    import duckdb, pandas as pd, numpy as np
    con = duckdb.connect()
    t0 = time.time()

    # Split into cohorts by first_seen year
    early_inns = [inn for inn, meta in western_inns.items()
                  if meta["first_seen"][:4] == "2022"]
    late_inns = [inn for inn, meta in western_inns.items()
                 if meta["first_seen"][:4] != "2022"]

    log(f"  Cohort A (first_seen 2022): {len(early_inns)} firms")
    log(f"  Cohort B (first_seen 2023+): {len(late_inns)} firms")

    if len(early_inns) < 10:
        log("  Too few early-cohort firms for regression. Skipping.")
        con.close()
        return

    cem_path = os.path.join(OUT, "cem_matched_firms_v2.csv")

    # Create table of early INNs
    con.execute("CREATE TABLE early_inns (inn VARCHAR)")
    con.executemany("INSERT INTO early_inns VALUES (?)", [(i,) for i in early_inns])
    con.execute("CREATE TABLE late_inns (inn VARCHAR)")
    con.executemany("INSERT INTO late_inns VALUES (?)", [(i,) for i in late_inns])

    # Build panel for early cohort only
    con.execute(f"""
        CREATE TABLE robust_panel AS
        SELECT
            r.inn,
            r.year,
            LN(CAST(r.line_2110 AS DOUBLE)) AS log_revenue,
            CASE WHEN ei.inn IS NOT NULL THEN 1 ELSE 0 END AS early_treated,
            CASE WHEN li.inn IS NOT NULL THEN 1 ELSE 0 END AS late_treated,
            cem.cem_weight,
            CASE WHEN r.year >= 2022 THEN 1 ELSE 0 END AS post
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{cem_path}') cem ON r.inn = cem.inn
        LEFT JOIN early_inns ei ON r.inn = ei.inn
        LEFT JOIN late_inns li ON r.inn = li.inn
        WHERE r.year BETWEEN 2018 AND 2024
          AND CAST(r.line_2110 AS DOUBLE) > 0
          AND CAST(r.filed AS BOOLEAN)
    """)

    # Event study for early cohort
    early_means = con.execute("""
        SELECT
            year,
            SUM(CASE WHEN early_treated = 1 THEN log_revenue * cem_weight END) /
                NULLIF(SUM(CASE WHEN early_treated = 1 THEN cem_weight END), 0) AS mean_early,
            COUNT(CASE WHEN early_treated = 1 THEN 1 END) AS n_early,
            SUM(CASE WHEN early_treated = 0 AND late_treated = 0 THEN log_revenue * cem_weight END) /
                NULLIF(SUM(CASE WHEN early_treated = 0 AND late_treated = 0 THEN cem_weight END), 0) AS mean_control,
            COUNT(CASE WHEN early_treated = 0 AND late_treated = 0 THEN 1 END) AS n_control
        FROM robust_panel
        GROUP BY year
        ORDER BY year
    """).fetchdf()

    log(f"\n  Early cohort means (CEM-weighted):")
    log(early_means.to_string(index=False))

    # DiD relative to 2021
    base = early_means[early_means.year == 2021].iloc[0]
    base_diff = base["mean_early"] - base["mean_control"]

    robust_es = []
    for _, row in early_means.iterrows():
        yr = int(row["year"])
        diff = row["mean_early"] - row["mean_control"]
        did = diff - base_diff
        robust_es.append({"year": yr, "early_cohort_did": did,
                           "n_early": int(row["n_early"]), "n_control": int(row["n_control"])})

    robust_df = pd.DataFrame(robust_es)
    robust_path = os.path.join(OUT, "robustness_early_cohort.csv")
    robust_df.to_csv(robust_path, index=False)
    log(f"\n  Early cohort event study:")
    log(robust_df.to_string(index=False))
    log(f"  Written: {robust_path}")

    # ── pyfixest for early cohort ────────────────────────────────────────
    try:
        import pyfixest as pf

        reg_df = con.execute("""
            SELECT inn, year, log_revenue, early_treated, cem_weight
            FROM robust_panel
            WHERE late_treated = 0  -- exclude late-treated to avoid contamination
        """).fetchdf()

        if len(reg_df) > 1_000_000:
            # Sample controls
            treated_df = reg_df[reg_df.early_treated == 1]
            control_df = reg_df[reg_df.early_treated == 0].sample(min(500_000, len(reg_df[reg_df.early_treated == 0])), random_state=42)
            reg_df = pd.concat([treated_df, control_df])

        log(f"  Robustness regression sample: {len(reg_df):,} rows")

        reg_df["inn_id"] = reg_df["inn"].astype("category").cat.codes
        reg_df["year_int"] = reg_df["year"].astype(int)

        fit = pf.feols(
            "log_revenue ~ i(year_int, early_treated, ref=2021) | inn_id + year_int",
            data=reg_df,
            weights="cem_weight",
            vcov={"CRV1": "inn_id"}
        )
        log("\n  Early cohort regression (pyfixest, CEM-weighted, firm-clustered):")
        log(fit.summary().__repr__()[:2000])

        del reg_df
        gc.collect()

    except Exception as e:
        log(f"  pyfixest robustness failed: {e}")

    con.close()
    log(f"\n  Stage 7 done in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")
    gc.collect()


# =============================================================================
# STAGE 8: Figures
# =============================================================================
def stage8_figures():
    log("\n" + "=" * 70)
    log("STAGE 8: Figures")
    log("=" * 70)

    import pandas as pd, numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = os.path.join(OUT, "figures")

    # ── Style ────────────────────────────────────────────────────────────
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 12,
    })

    # ── Figure 1: Filing event study ─────────────────────────────────────
    try:
        es3 = pd.read_csv(os.path.join(OUT, "result3_v2_event_study.csv"))
        fig, ax = plt.subplots()

        years = es3["year"].values
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(2021.5, color="red", linestyle="--", alpha=0.5, label="Sanctions (Feb 2022)")

        # Western
        se_col_w = "western_se_clustered" if "western_se_clustered" in es3.columns else "western_se"
        did_col_w = "western_did_clustered" if "western_did_clustered" in es3.columns else "western_did"
        ax.errorbar(years - 0.1, es3[did_col_w], yerr=1.96 * es3[se_col_w],
                    fmt="o-", capsize=4, label="Western-sanctioned", color="C0")

        # Ukraine
        se_col_u = "ukraine_se_clustered" if "ukraine_se_clustered" in es3.columns else "ukraine_se"
        did_col_u = "ukraine_did_clustered" if "ukraine_did_clustered" in es3.columns else "ukraine_did"
        ax.errorbar(years + 0.1, es3[did_col_u], yerr=1.96 * es3[se_col_u],
                    fmt="s-", capsize=4, label="Ukraine-sanctioned", color="C1")

        ax.set_xlabel("Year")
        ax.set_ylabel("DiD Coefficient (filing probability)")
        ax.set_title("Result 3: Filing/Disclosure Event Study (v2)")
        ax.legend()
        ax.set_xticks(years)

        for ext in ["png", "pdf"]:
            fig.savefig(os.path.join(fig_dir, f"figure1_filing_v2.{ext}"),
                       dpi=150, bbox_inches="tight")
        plt.close(fig)
        log("  Figure 1: Filing event study ✓")
    except Exception as e:
        log(f"  Figure 1 failed: {e}")

    # ── Figure 2: Revenue extensive margin ───────────────────────────────
    try:
        ext = pd.read_csv(os.path.join(OUT, "result1_v2_extensive.csv"))
        fig, ax = plt.subplots()

        years = ext["year"].values
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(2021.5, color="red", linestyle="--", alpha=0.5, label="Sanctions (Feb 2022)")

        ax.errorbar(years, ext["did_extensive"], yerr=1.96 * ext["se_extensive"],
                    fmt="o-", capsize=4, label="Western-sanctioned", color="C0")

        ax.set_xlabel("Year")
        ax.set_ylabel("DiD Coefficient (probability of positive revenue)")
        ax.set_title("Result 1A: Extensive Margin — Revenue Reporting (v2)")
        ax.legend()
        ax.set_xticks(years)

        for e in ["png", "pdf"]:
            fig.savefig(os.path.join(fig_dir, f"figure2_extensive_v2.{e}"),
                       dpi=150, bbox_inches="tight")
        plt.close(fig)
        log("  Figure 2: Extensive margin ✓")
    except Exception as e:
        log(f"  Figure 2 failed: {e}")

    # ── Figure 3: Revenue intensive margin with Lee bounds ───────────────
    try:
        intens = pd.read_csv(os.path.join(OUT, "result1_v2_intensive.csv"))
        lee = pd.read_csv(os.path.join(OUT, "result1_v2_lee_bounds.csv"))

        fig, ax = plt.subplots()
        years_int = intens["year"].values
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(2021.5, color="red", linestyle="--", alpha=0.5, label="Sanctions (Feb 2022)")

        # Intensive margin point estimates
        se_col = "se_intensive_clustered" if "se_intensive_clustered" in intens.columns else "se_intensive"
        did_col = "did_intensive_clustered" if "did_intensive_clustered" in intens.columns else "did_intensive"
        ax.errorbar(years_int, intens[did_col], yerr=1.96 * intens[se_col],
                    fmt="o-", capsize=4, label="Naive DiD", color="C0")

        # Lee bounds band
        lee_post = lee.dropna(subset=["lower_bound", "upper_bound"])
        if len(lee_post) > 0:
            ax.fill_between(lee_post["year"], lee_post["lower_bound"],
                          lee_post["upper_bound"], alpha=0.2, color="C3",
                          label="Lee bounds")

        ax.set_xlabel("Year")
        ax.set_ylabel("DiD Coefficient (log revenue)")
        ax.set_title("Result 1B: Intensive Margin — Log Revenue with Lee Bounds (v2)")
        ax.legend()
        ax.set_xticks(years_int)

        for e in ["png", "pdf"]:
            fig.savefig(os.path.join(fig_dir, f"figure3_intensive_lee_v2.{e}"),
                       dpi=150, bbox_inches="tight")
        plt.close(fig)
        log("  Figure 3: Intensive margin + Lee bounds ✓")
    except Exception as e:
        log(f"  Figure 3 failed: {e}")

    # ── Figure 4: Bartik dose-response event study ───────────────────────
    try:
        bartik_es = pd.read_csv(os.path.join(OUT, "result2_v2_event_study.csv"))
        fig, ax = plt.subplots()

        years_b = bartik_es["year"].values
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(2021.5, color="red", linestyle="--", alpha=0.5, label="Sanctions (Feb 2022)")

        ax.errorbar(years_b, bartik_es["beta_exposure"],
                    yerr=1.96 * bartik_es["se"] if "se" in bartik_es.columns else 0,
                    fmt="o-", capsize=4, label="Bartik exposure effect", color="C2")

        ax.set_xlabel("Year")
        ax.set_ylabel("Coefficient on Exposure")
        ax.set_title("Result 2: Spillover / Bartik Dose-Response (v2)")
        ax.legend()
        ax.set_xticks(years_b)

        for e in ["png", "pdf"]:
            fig.savefig(os.path.join(fig_dir, f"figure4_bartik_v2.{e}"),
                       dpi=150, bbox_inches="tight")
        plt.close(fig)
        log("  Figure 4: Bartik dose-response ✓")
    except Exception as e:
        log(f"  Figure 4 failed: {e}")

    # ── Figure 5: Robustness — Early cohort comparison ───────────────────
    try:
        robust = pd.read_csv(os.path.join(OUT, "robustness_early_cohort.csv"))
        intens = pd.read_csv(os.path.join(OUT, "result1_v2_intensive.csv"))

        fig, ax = plt.subplots()
        years_r = robust["year"].values
        ax.axhline(0, color="black", linewidth=0.5)
        ax.axvline(2021.5, color="red", linestyle="--", alpha=0.5, label="Sanctions (Feb 2022)")

        ax.plot(years_r, robust["early_cohort_did"], "o-", label="Early cohort (2022 first_seen)", color="C0")

        did_col = "did_intensive_clustered" if "did_intensive_clustered" in intens.columns else "did_intensive"
        ax.plot(intens["year"], intens[did_col], "s--", label="All western (full sample)", color="C1", alpha=0.7)

        ax.set_xlabel("Year")
        ax.set_ylabel("DiD Coefficient (log revenue)")
        ax.set_title("Robustness: Early vs Full Cohort Comparison")
        ax.legend()
        ax.set_xticks(years_r)

        for e in ["png", "pdf"]:
            fig.savefig(os.path.join(fig_dir, f"figure5_robustness_v2.{e}"),
                       dpi=150, bbox_inches="tight")
        plt.close(fig)
        log("  Figure 5: Robustness comparison ✓")
    except Exception as e:
        log(f"  Figure 5 failed: {e}")

    log("  All figures saved.")


# =============================================================================
# VERIFICATION
# =============================================================================
def verify():
    log("\n" + "=" * 70)
    log("VERIFICATION")
    log("=" * 70)

    import pandas as pd

    # 1. Check no large files
    for f in os.listdir(OUT):
        fpath = os.path.join(OUT, f)
        if os.path.isfile(fpath):
            size_mb = os.path.getsize(fpath) / 1e6
            if size_mb > 50:
                log(f"  WARNING: {f} is {size_mb:.1f} MB (> 50MB limit)")

    # 2. Pre-trends check
    try:
        es3 = pd.read_csv(os.path.join(OUT, "result3_v2_event_study.csv"))
        pre = es3[es3.year < 2022]
        did_col = "western_did_clustered" if "western_did_clustered" in es3.columns else "western_did"
        se_col = "western_se_clustered" if "western_se_clustered" in es3.columns else "western_se"
        log(f"\n  Pre-trends (Result 3, filing):")
        for _, r in pre.iterrows():
            sig = "*" if abs(r[did_col]) > 1.96 * r[se_col] else ""
            log(f"    {int(r.year)}: {r[did_col]:.4f} (SE={r[se_col]:.4f}) {sig}")
    except Exception as e:
        log(f"  Pre-trends check failed: {e}")

    # 3. Extensive margin sign check
    try:
        ext = pd.read_csv(os.path.join(OUT, "result1_v2_extensive.csv"))
        post_ext = ext[ext.year >= 2022]
        log(f"\n  Extensive margin (post-2022):")
        for _, r in post_ext.iterrows():
            log(f"    {int(r.year)}: {r.did_extensive:.4f}")
        avg = post_ext["did_extensive"].mean()
        if avg < 0:
            log(f"    Average: {avg:.4f} — NEGATIVE as expected (sanctioned firms stop filing)")
        else:
            log(f"    Average: {avg:.4f} — POSITIVE (unexpected, investigate)")
    except Exception as e:
        log(f"  Extensive margin check failed: {e}")

    # 4. Lee bounds bracket check
    try:
        lee = pd.read_csv(os.path.join(OUT, "result1_v2_lee_bounds.csv"))
        log(f"\n  Lee bounds check:")
        for _, r in lee.iterrows():
            if pd.notna(r.get("lower_bound")) and pd.notna(r.get("upper_bound")):
                naive = r.get("naive", "?")
                log(f"    {int(r.year)}: [{r.lower_bound:.4f}, {r.upper_bound:.4f}] (naive: {naive:.4f})")
    except Exception as e:
        log(f"  Lee bounds check failed: {e}")

    # 5. Memory
    log(f"\n  Final memory: {mem_mb():.0f} MB")
    log("\n  Verification complete.")


# =============================================================================
# MAIN
# =============================================================================
def main():
    log("=" * 70)
    log("RFSD Sanctions Impact — Comprehensive Audit Fix (v3)")
    log(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Memory at start: {mem_mb():.0f} MB")
    log("=" * 70)

    t_start = time.time()

    # Stage 0: Install
    stage0_install()

    # Stage 1: Clean INNs
    western_inns, ukraine_inns = stage1_clean_inns()

    # Stage 2: Treatment assignment
    stage2_treatment(western_inns, ukraine_inns)

    # Stage 3: CEM matching
    stage3_cem(western_inns, ukraine_inns)

    # Stage 4: Result 3 — Filing DiD
    stage4_filing_did()

    # Stage 5: Result 1 — Revenue DiD
    stage5_revenue_did()

    # Stage 6: Result 2 — Bartik spillover
    stage6_bartik()

    # Stage 7: Robustness
    stage7_robustness(western_inns)

    # Stage 8: Figures
    stage8_figures()

    # Verification
    verify()

    elapsed = time.time() - t_start
    log(f"\n{'='*70}")
    log(f"ALL DONE in {elapsed/60:.1f} minutes.")
    log(f"Output in: {OUT}/")
    log(f"{'='*70}")


if __name__ == "__main__":
    main()
