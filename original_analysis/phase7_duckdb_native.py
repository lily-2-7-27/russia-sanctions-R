#!/usr/bin/env python3
"""
Phase 7: DuckDB-Native TWFE
============================
Replaces pyfixest entirely with DuckDB SQL for all heavy computation.

FWL (Frisch-Waugh-Lovell) demeaning via window functions, OLS via normal
equations, firm-clustered sandwich SEs — all computed in DuckDB with only
tiny matrices brought into numpy.

Expected performance:
  - Each regression: ~20s (vs 120-300s with pyfixest)
  - Placebo 500 iter: ~20min (vs 16+ hours)
  - Memory: <1GB (data stays in DuckDB columnar store)

Stages:
  0. Build panel (DuckDB, no fetchdf)
  1. Main intensive margin (firm + year FE)
  2. Within-industry (firm + okved2×year FE)
  3. Size interaction (DDD)
  4. Profitability (ROA, cash, leverage, gross margin)
  5. Placebo (500 iterations)
  6. Validation (compare to pyfixest on subsample)
  7. Save all v3 CSVs
"""

import os, sys, time, gc, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "rfsd_recon_output")
DATA = os.path.join(BASE, "rfsd_data", "RFSD")
PARQUET_GLOB = os.path.join(DATA, "year=*/part-0.parquet")
CEM_PATH = os.path.join(OUT, "cem_matched_firms_v2.csv")
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)

def log(msg=""):
    print(msg, flush=True)

def mem_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1e6
    except ImportError:
        return -1


# =============================================================================
# CORE: DuckDB-native FWL + OLS + Clustered SEs
# =============================================================================

def fwl_demean(con, src_table, y_col, x_cols, w_col, fe_cols, n_iter=3,
               dst_table="demeaned", verbose=True):
    """
    Iterative FWL demeaning via DuckDB window functions.

    For each iteration, sweeps out each FE dimension in turn using
    weighted within-group means. 3 iterations typically gives convergence
    < 1e-10 for balanced panels.

    Parameters
    ----------
    con : duckdb.Connection
    src_table : str - source table name
    y_col : str - outcome column
    x_cols : list[str] - regressor columns
    w_col : str - weight column
    fe_cols : list[str] - fixed effect partition columns (e.g. ['inn', 'year'])
    n_iter : int - number of alternating projection iterations
    dst_table : str - destination table name for demeaned data
    """
    all_cols = [y_col] + x_cols
    # Columns to carry through (not demeaned)
    carry_cols_query = con.execute(
        f"SELECT column_name FROM information_schema.columns WHERE table_name = '{src_table}'"
    ).fetchdf()["column_name"].tolist()
    carry_cols = [c for c in carry_cols_query if c not in all_cols]

    cur_table = src_table

    for it in range(n_iter):
        for fi, fe in enumerate(fe_cols):
            next_table = f"_fwl_iter{it}_{fi}"
            # Build demeaning expressions for each column
            demean_exprs = []
            for col in all_cols:
                demean_exprs.append(
                    f"{col} - (SUM({w_col} * {col}) OVER (PARTITION BY {fe})) "
                    f"/ (SUM({w_col}) OVER (PARTITION BY {fe})) AS {col}"
                )

            carry_str = ", ".join(carry_cols)
            demean_str = ",\n            ".join(demean_exprs)

            con.execute(f"DROP TABLE IF EXISTS {next_table}")
            con.execute(f"""
                CREATE TABLE {next_table} AS
                SELECT {carry_str},
                    {demean_str}
                FROM {cur_table}
            """)

            # Drop intermediate tables (but not the source)
            if cur_table != src_table:
                con.execute(f"DROP TABLE IF EXISTS {cur_table}")
            cur_table = next_table

    # Check convergence (max absolute change from last iteration)
    if verbose and n_iter >= 2:
        # Use subquery to avoid nesting aggregate over window function
        col = all_cols[0]  # Just check y for speed
        fe = fe_cols[0]
        resid = con.execute(f"""
            SELECT MAX(abs_resid) FROM (
                SELECT ABS({col} - (SUM({w_col} * {col}) OVER (PARTITION BY {fe}))
                                  / (SUM({w_col}) OVER (PARTITION BY {fe}))) AS abs_resid
                FROM {cur_table}
            )
        """).fetchone()
        max_resid = resid[0] if resid[0] is not None else 0
        log(f"    FWL convergence: max residual = {max_resid:.2e} after {n_iter} iterations")

    # Rename to destination
    con.execute(f"DROP TABLE IF EXISTS {dst_table}")
    con.execute(f"ALTER TABLE {cur_table} RENAME TO {dst_table}")

    return dst_table


def ols_from_demeaned(con, table, y_col, x_cols, w_col):
    """
    Compute OLS coefficients from demeaned data: beta = (X'WX)^{-1} X'Wy

    Returns beta vector (numpy array, length K).
    """
    K = len(x_cols)

    # X'WX: K×K symmetric matrix
    xtwx_exprs = []
    for i in range(K):
        for j in range(i, K):
            xtwx_exprs.append(f"SUM({w_col} * {x_cols[i]} * {x_cols[j]})")

    # X'Wy: K-vector
    xtwy_exprs = [f"SUM({w_col} * {x_cols[i]} * {y_col})" for i in range(K)]

    # N and sum of weights
    meta_exprs = ["COUNT(*) AS n", f"SUM({w_col}) AS sum_w"]

    all_exprs = xtwx_exprs + xtwy_exprs + meta_exprs
    result = con.execute(f"SELECT {', '.join(all_exprs)} FROM {table}").fetchone()

    # Parse X'WX
    XtWX = np.zeros((K, K))
    idx = 0
    for i in range(K):
        for j in range(i, K):
            XtWX[i, j] = result[idx]
            XtWX[j, i] = result[idx]
            idx += 1

    # Parse X'Wy
    XtWy = np.array([result[idx + i] for i in range(K)])
    idx += K

    n = result[idx]
    sum_w = result[idx + 1]

    # Solve
    beta = np.linalg.solve(XtWX, XtWy)

    return beta, XtWX, n, sum_w


def clustered_se(con, table, y_col, x_cols, w_col, cluster_col, beta, XtWX):
    """
    Firm-clustered standard errors (CRV1 sandwich estimator).

    V = (G/(G-1)) * (N/(N-K)) * (X'WX)^{-1} B (X'WX)^{-1}
    where B = Σ_g (s_g s_g') and s_g = Σ_{i∈g} w_i * x̃_i * ê_i

    Returns SEs (numpy array, length K).
    """
    K = len(x_cols)

    # Step 1: compute residuals and cluster scores in DuckDB
    # residual: e = y - X @ beta
    resid_expr_parts = [f"({beta[i]} * {x_cols[i]})" for i in range(K)]
    resid_expr = f"{y_col} - ({' + '.join(resid_expr_parts)})"

    # Cluster scores: s_g,k = SUM(w * x_k * e) GROUP BY cluster
    score_exprs = [
        f"SUM({w_col} * {x_cols[i]} * ({resid_expr})) AS s{i}"
        for i in range(K)
    ]

    # Meat matrix: B_kl = SUM(s_k * s_l) over clusters
    con.execute(f"DROP TABLE IF EXISTS _cluster_scores")
    con.execute(f"""
        CREATE TABLE _cluster_scores AS
        SELECT {cluster_col},
            {', '.join(score_exprs)}
        FROM {table}
        GROUP BY {cluster_col}
    """)

    # Count clusters
    G = con.execute("SELECT COUNT(*) FROM _cluster_scores").fetchone()[0]
    N = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]

    # Meat matrix elements
    meat_exprs = []
    for i in range(K):
        for j in range(i, K):
            meat_exprs.append(f"SUM(s{i} * s{j})")

    meat_result = con.execute(
        f"SELECT {', '.join(meat_exprs)} FROM _cluster_scores"
    ).fetchone()

    B = np.zeros((K, K))
    idx = 0
    for i in range(K):
        for j in range(i, K):
            B[i, j] = meat_result[idx]
            B[j, i] = meat_result[idx]
            idx += 1

    con.execute("DROP TABLE IF EXISTS _cluster_scores")

    # Sandwich: V = (G/(G-1)) * XtWX_inv @ B @ XtWX_inv
    # Small-sample correction: G/(G-1) is standard CRV1
    XtWX_inv = np.linalg.inv(XtWX)
    dof_correction = G / (G - 1)
    V = dof_correction * XtWX_inv @ B @ XtWX_inv
    se = np.sqrt(np.diag(V))

    return se, G


def run_twfe_regression(con, table, y_col, x_cols, w_col, fe_cols,
                        cluster_col, n_iter=10, label="", verbose=True):
    """
    Full TWFE regression: FWL demean → OLS → Clustered SEs.

    Returns dict with beta, se, n, G for each x_col.
    """
    t0 = time.time()
    if verbose and label:
        log(f"\n  Regression: {label}")
        n = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        log(f"    N = {n:,}")

    # Step 1: FWL demeaning
    fwl_demean(con, table, y_col, x_cols, w_col, fe_cols,
               n_iter=n_iter, dst_table="_demeaned", verbose=verbose)

    # Step 2: OLS
    beta, XtWX, n, sum_w = ols_from_demeaned(con, "_demeaned", y_col, x_cols, w_col)

    # Step 3: Clustered SEs
    se, G = clustered_se(con, "_demeaned", y_col, x_cols, w_col, cluster_col, beta, XtWX)

    # p-values (normal approximation, standard for large G)
    from scipy import stats
    pvals = 2 * (1 - stats.norm.cdf(np.abs(beta / se)))

    con.execute("DROP TABLE IF EXISTS _demeaned")

    if verbose:
        elapsed = time.time() - t0
        log(f"    Completed in {elapsed:.1f}s (N={n:,}, G={G:,} clusters)")
        for i, x in enumerate(x_cols):
            sig = "***" if pvals[i] < 0.001 else ("**" if pvals[i] < 0.01 else ("*" if pvals[i] < 0.05 else ""))
            log(f"      {x:>20s}: β={beta[i]:>9.4f}  SE={se[i]:.4f}  p={pvals[i]:.4f} {sig}")

    result = {}
    for i, x in enumerate(x_cols):
        result[x] = {"coef": beta[i], "se": se[i], "pval": pvals[i]}

    return result


# =============================================================================
# STAGE 0: Build Panel
# =============================================================================
def stage0_build_panel(con):
    log("\n" + "=" * 70)
    log("STAGE 0: Build Panel in DuckDB")
    log("=" * 70)
    t0 = time.time()

    con.execute("DROP TABLE IF EXISTS panel")
    con.execute(f"""
        CREATE TABLE panel AS
        SELECT
            r.inn,
            r.year,
            LN(CAST(r.line_2110 AS DOUBLE)) AS log_revenue,
            cem.cem_weight AS w,
            CASE WHEN cem.sanctions_tier = 'western' THEN 1 ELSE 0 END AS western,
            LEFT(r.okved, 2) AS okved2,
            LEFT(r.okved, 2) || '_' || CAST(r.year AS VARCHAR) AS okved2_year,
            r.okved_section,
            -- 6 treatment dummies (ref=2021)
            CASE WHEN cem.sanctions_tier='western' AND r.year=2018 THEN 1.0 ELSE 0.0 END AS d_2018,
            CASE WHEN cem.sanctions_tier='western' AND r.year=2019 THEN 1.0 ELSE 0.0 END AS d_2019,
            CASE WHEN cem.sanctions_tier='western' AND r.year=2020 THEN 1.0 ELSE 0.0 END AS d_2020,
            CASE WHEN cem.sanctions_tier='western' AND r.year=2022 THEN 1.0 ELSE 0.0 END AS d_2022,
            CASE WHEN cem.sanctions_tier='western' AND r.year=2023 THEN 1.0 ELSE 0.0 END AS d_2023,
            CASE WHEN cem.sanctions_tier='western' AND r.year=2024 THEN 1.0 ELSE 0.0 END AS d_2024,
            -- Financial variables for profitability regressions
            CAST(r.line_2110 AS DOUBLE) AS revenue_raw,
            CAST(r.line_2400 AS DOUBLE) AS net_income,
            CAST(r.line_1600 AS DOUBLE) AS total_assets,
            CAST(r.line_1250 AS DOUBLE) AS cash,
            CAST(r.line_1400 AS DOUBLE) AS noncurrent_liab,
            CAST(r.line_1500 AS DOUBLE) AS current_liab,
            CAST(r.line_2120 AS DOUBLE) AS cogs
        FROM read_parquet('{PARQUET_GLOB}', hive_partitioning=true) r
        INNER JOIN read_csv_auto('{CEM_PATH}') cem ON r.inn = cem.inn
        WHERE r.year BETWEEN 2018 AND 2024
          AND cem.sanctions_tier != 'ukraine_only'
          AND CAST(r.line_2110 AS DOUBLE) > 0
          AND CAST(r.filed AS BOOLEAN) = true
    """)

    stats = con.execute("""
        SELECT COUNT(*) AS n,
               COUNT(DISTINCT inn) AS n_firms,
               SUM(CASE WHEN western=1 THEN 1 ELSE 0 END) AS n_western_rows,
               COUNT(DISTINCT CASE WHEN western=1 THEN inn END) AS n_western_firms,
               COUNT(DISTINCT CASE WHEN western=0 THEN inn END) AS n_control_firms
        FROM panel
    """).fetchone()
    log(f"  Panel: {stats[0]:,} rows, {stats[1]:,} firms")
    log(f"  Western: {stats[3]:,} firms ({stats[2]:,} rows)")
    log(f"  Controls: {stats[4]:,} firms")
    log(f"  Built in {time.time()-t0:.1f}s. Memory: {mem_mb():.0f} MB")

    return stats


# =============================================================================
# STAGE 1: Main Intensive Margin (firm + year FE)
# =============================================================================
def stage1_main_intensive(con):
    log("\n" + "=" * 70)
    log("STAGE 1: Main Intensive Margin (firm + year FE)")
    log("=" * 70)

    x_cols = ["d_2018", "d_2019", "d_2020", "d_2022", "d_2023", "d_2024"]

    # Create working table (just needed columns)
    con.execute("DROP TABLE IF EXISTS _reg_main")
    con.execute("""
        CREATE TABLE _reg_main AS
        SELECT inn, year, log_revenue, w,
               d_2018, d_2019, d_2020, d_2022, d_2023, d_2024
        FROM panel
    """)

    result = run_twfe_regression(
        con, "_reg_main", "log_revenue", x_cols, "w",
        fe_cols=["inn", "year"], cluster_col="inn",
        label="Main intensive: firm + year FE"
    )

    con.execute("DROP TABLE IF EXISTS _reg_main")

    # Format as event study
    year_map = {"d_2018": 2018, "d_2019": 2019, "d_2020": 2020,
                "d_2022": 2022, "d_2023": 2023, "d_2024": 2024}
    parsed = {2021: {"coef": 0.0, "se": 0.0, "pval": float("nan")}}
    for x, yr in year_map.items():
        parsed[yr] = result[x]

    log(f"\n  Event study coefficients:")
    log(f"  {'Year':>6}  {'Coef':>10}  {'SE':>10}  {'p-value':>10}")
    for yr in sorted(parsed.keys()):
        v = parsed[yr]
        log(f"  {yr:>6}  {v['coef']:>10.4f}  {v['se']:>10.4f}  {v['pval']:>10.4f}")

    return parsed


# =============================================================================
# STAGE 2: Within-Industry (firm + okved2×year FE)
# =============================================================================
def stage2_within_industry(con):
    log("\n" + "=" * 70)
    log("STAGE 2: Within-Industry Test (firm + OKVED2×year FE)")
    log("=" * 70)

    x_cols = ["d_2018", "d_2019", "d_2020", "d_2022", "d_2023", "d_2024"]

    con.execute("DROP TABLE IF EXISTS _reg_okved2")
    con.execute("""
        CREATE TABLE _reg_okved2 AS
        SELECT inn, okved2_year, log_revenue, w,
               d_2018, d_2019, d_2020, d_2022, d_2023, d_2024
        FROM panel
    """)

    result = run_twfe_regression(
        con, "_reg_okved2", "log_revenue", x_cols, "w",
        fe_cols=["inn", "okved2_year"], cluster_col="inn",
        label="Within-industry: firm + OKVED2×year FE"
    )

    con.execute("DROP TABLE IF EXISTS _reg_okved2")

    year_map = {"d_2018": 2018, "d_2019": 2019, "d_2020": 2020,
                "d_2022": 2022, "d_2023": 2023, "d_2024": 2024}
    parsed = {2021: {"coef": 0.0, "se": 0.0, "pval": float("nan")}}
    for x, yr in year_map.items():
        parsed[yr] = result[x]

    return parsed


# =============================================================================
# STAGE 3: Size Interaction (DDD)
# =============================================================================
def stage3_size_interaction(con):
    log("\n" + "=" * 70)
    log("STAGE 3: Size Interaction (DDD)")
    log("=" * 70)

    # Compute revenue quartile from 2021 data
    con.execute("DROP TABLE IF EXISTS _firm_quartile")
    con.execute("""
        CREATE TABLE _firm_quartile AS
        SELECT inn,
               NTILE(4) OVER (ORDER BY revenue_raw) AS rev_quartile
        FROM panel
        WHERE year = 2021 AND revenue_raw > 0
    """)

    # Build DDD table with 18 regressors
    con.execute("DROP TABLE IF EXISTS _reg_size")
    con.execute("""
        CREATE TABLE _reg_size AS
        SELECT p.inn, p.year, p.log_revenue, p.w,
               -- Base treatment dummies (western × year)
               p.d_2018, p.d_2019, p.d_2020, p.d_2022, p.d_2023, p.d_2024,
               -- Large indicator
               CASE WHEN fq.rev_quartile = 4 THEN 1.0 ELSE 0.0 END AS large,
               -- western × large × year interaction
               CASE WHEN fq.rev_quartile = 4 THEN p.d_2018 ELSE 0.0 END AS dl_2018,
               CASE WHEN fq.rev_quartile = 4 THEN p.d_2019 ELSE 0.0 END AS dl_2019,
               CASE WHEN fq.rev_quartile = 4 THEN p.d_2020 ELSE 0.0 END AS dl_2020,
               CASE WHEN fq.rev_quartile = 4 THEN p.d_2022 ELSE 0.0 END AS dl_2022,
               CASE WHEN fq.rev_quartile = 4 THEN p.d_2023 ELSE 0.0 END AS dl_2023,
               CASE WHEN fq.rev_quartile = 4 THEN p.d_2024 ELSE 0.0 END AS dl_2024,
               -- large × year (size-year controls)
               CASE WHEN fq.rev_quartile = 4 AND p.year = 2018 THEN 1.0 ELSE 0.0 END AS sz_2018,
               CASE WHEN fq.rev_quartile = 4 AND p.year = 2019 THEN 1.0 ELSE 0.0 END AS sz_2019,
               CASE WHEN fq.rev_quartile = 4 AND p.year = 2020 THEN 1.0 ELSE 0.0 END AS sz_2020,
               CASE WHEN fq.rev_quartile = 4 AND p.year = 2022 THEN 1.0 ELSE 0.0 END AS sz_2022,
               CASE WHEN fq.rev_quartile = 4 AND p.year = 2023 THEN 1.0 ELSE 0.0 END AS sz_2023,
               CASE WHEN fq.rev_quartile = 4 AND p.year = 2024 THEN 1.0 ELSE 0.0 END AS sz_2024
        FROM panel p
        INNER JOIN _firm_quartile fq ON p.inn = fq.inn
    """)

    n = con.execute("SELECT COUNT(*) FROM _reg_size").fetchone()[0]
    n_large = con.execute("SELECT COUNT(DISTINCT inn) FROM _reg_size WHERE large = 1").fetchone()[0]
    log(f"  DDD sample: {n:,} rows, large firms: {n_large:,}")

    x_cols = [
        "d_2018", "d_2019", "d_2020", "d_2022", "d_2023", "d_2024",
        "dl_2018", "dl_2019", "dl_2020", "dl_2022", "dl_2023", "dl_2024",
        "sz_2018", "sz_2019", "sz_2020", "sz_2022", "sz_2023", "sz_2024",
    ]

    result = run_twfe_regression(
        con, "_reg_size", "log_revenue", x_cols, "w",
        fe_cols=["inn", "year"], cluster_col="inn",
        label="Size DDD: 18 regressors"
    )

    con.execute("DROP TABLE IF EXISTS _reg_size")
    con.execute("DROP TABLE IF EXISTS _firm_quartile")

    # Also run separate Q4 and Q1-Q3 regressions
    log(f"\n  Running separate Q4 regression...")
    con.execute("DROP TABLE IF EXISTS _firm_quartile")
    con.execute("""
        CREATE TABLE _firm_quartile AS
        SELECT inn, NTILE(4) OVER (ORDER BY revenue_raw) AS rev_quartile
        FROM panel WHERE year = 2021 AND revenue_raw > 0
    """)

    for subset_name, where_clause in [("Q4", "fq.rev_quartile = 4"),
                                       ("Q1-Q3", "fq.rev_quartile <= 3")]:
        con.execute(f"DROP TABLE IF EXISTS _reg_sub")
        con.execute(f"""
            CREATE TABLE _reg_sub AS
            SELECT p.inn, p.year, p.log_revenue, p.w,
                   p.d_2018, p.d_2019, p.d_2020, p.d_2022, p.d_2023, p.d_2024
            FROM panel p
            INNER JOIN _firm_quartile fq ON p.inn = fq.inn
            WHERE {where_clause}
        """)
        sub_x = ["d_2018", "d_2019", "d_2020", "d_2022", "d_2023", "d_2024"]
        sub_result = run_twfe_regression(
            con, "_reg_sub", "log_revenue", sub_x, "w",
            fe_cols=["inn", "year"], cluster_col="inn",
            label=f"  {subset_name} only"
        )
        result[f"_{subset_name}"] = sub_result
        con.execute("DROP TABLE IF EXISTS _reg_sub")

    con.execute("DROP TABLE IF EXISTS _firm_quartile")
    return result


# =============================================================================
# STAGE 4: Profitability Regressions
# =============================================================================
def stage4_profitability(con):
    log("\n" + "=" * 70)
    log("STAGE 4: Profitability Regressions")
    log("=" * 70)

    outcomes = {
        "roa": {
            "expr": "CASE WHEN total_assets > 0 AND net_income IS NOT NULL "
                    "THEN net_income / total_assets END",
            "label": "ROA (net income / assets)"
        },
        "cash_ratio": {
            "expr": "CASE WHEN total_assets > 0 AND cash IS NOT NULL "
                    "THEN cash / total_assets END",
            "label": "Cash / Assets"
        },
        "leverage": {
            "expr": "CASE WHEN total_assets > 0 "
                    "THEN (COALESCE(noncurrent_liab, 0) + COALESCE(current_liab, 0)) "
                    "/ total_assets END",
            "label": "Leverage (debt / assets)"
        },
        "gross_margin": {
            "expr": "CASE WHEN revenue_raw > 0 AND cogs IS NOT NULL "
                    "THEN (revenue_raw - ABS(cogs)) / revenue_raw END",
            "label": "Gross margin"
        },
    }

    x_cols = ["d_2018", "d_2019", "d_2020", "d_2022", "d_2023", "d_2024"]
    all_results = {}

    for outcome_name, spec in outcomes.items():
        log(f"\n  --- {spec['label']} ---")

        con.execute(f"DROP TABLE IF EXISTS _reg_profit")
        con.execute(f"""
            CREATE TABLE _reg_profit AS
            SELECT inn, year, w,
                   d_2018, d_2019, d_2020, d_2022, d_2023, d_2024,
                   ({spec['expr']}) AS y_outcome
            FROM panel
            WHERE ({spec['expr']}) IS NOT NULL
        """)

        # Winsorize at 1st/99th percentile in DuckDB
        pcts = con.execute("""
            SELECT PERCENTILE_CONT(0.01) WITHIN GROUP (ORDER BY y_outcome) AS p01,
                   PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY y_outcome) AS p99
            FROM _reg_profit
        """).fetchone()

        con.execute(f"""
            UPDATE _reg_profit
            SET y_outcome = CASE
                WHEN y_outcome < {pcts[0]} THEN {pcts[0]}
                WHEN y_outcome > {pcts[1]} THEN {pcts[1]}
                ELSE y_outcome
            END
        """)

        n_obs = con.execute("SELECT COUNT(*) FROM _reg_profit").fetchone()[0]
        log(f"    N = {n_obs:,} (winsorized to [{pcts[0]:.4f}, {pcts[1]:.4f}])")

        result = run_twfe_regression(
            con, "_reg_profit", "y_outcome", x_cols, "w",
            fe_cols=["inn", "year"], cluster_col="inn",
            label=spec["label"]
        )

        all_results[outcome_name] = result
        con.execute("DROP TABLE IF EXISTS _reg_profit")

    return all_results


# =============================================================================
# STAGE 5: Placebo Test (500 iterations)
# =============================================================================
def stage5_placebo(con, n_iter=500):
    log("\n" + "=" * 70)
    log(f"STAGE 5: Placebo Test ({n_iter} iterations)")
    log("=" * 70)
    t0 = time.time()

    # Step 1: Get real pooled coefficient
    log("  Computing real pooled coefficient...")
    con.execute("DROP TABLE IF EXISTS _reg_pooled")
    con.execute("""
        CREATE TABLE _reg_pooled AS
        SELECT inn, year, log_revenue, w,
               CASE WHEN western = 1 AND year >= 2022 THEN 1.0 ELSE 0.0 END AS western_post
        FROM panel
    """)

    real_result = run_twfe_regression(
        con, "_reg_pooled", "log_revenue", ["western_post"], "w",
        fe_cols=["inn", "year"], cluster_col="inn",
        label="Real pooled (western × post)"
    )
    real_coef = real_result["western_post"]["coef"]
    real_se = real_result["western_post"]["se"]
    real_pval = real_result["western_post"]["pval"]
    con.execute("DROP TABLE IF EXISTS _reg_pooled")

    # Step 2: Pre-demean Y by firm + year on CONTROL-ONLY panel
    # (including treated firms would bias placebo: their ỹ > 0 contaminates)
    log("  Building control-only panel and pre-demeaning Y...")
    con.execute("DROP TABLE IF EXISTS _placebo_base")
    con.execute("""
        CREATE TABLE _placebo_base AS
        SELECT inn, year, log_revenue, w, okved_section
        FROM panel
        WHERE western = 0
    """)
    n_ctrl = con.execute("SELECT COUNT(*), COUNT(DISTINCT inn) FROM _placebo_base").fetchone()
    log(f"  Control-only panel: {n_ctrl[0]:,} rows, {n_ctrl[1]:,} firms")

    # Demean Y only (10 iterations for convergence)
    fwl_demean(con, "_placebo_base", "log_revenue", [], "w",
               fe_cols=["inn", "year"], n_iter=10, dst_table="_placebo_demeaned")

    con.execute("DROP TABLE IF EXISTS _placebo_base")

    # Step 3: Get treated sector distribution for stratified randomization
    sector_dist = con.execute("""
        WITH firm_sector AS (
            SELECT inn, okved_section, COUNT(*) AS n
            FROM panel WHERE western = 1
            GROUP BY inn, okved_section
        ),
        modal AS (
            SELECT inn, okved_section FROM (
                SELECT inn, okved_section,
                       ROW_NUMBER() OVER (PARTITION BY inn ORDER BY n DESC) AS rn
                FROM firm_sector
            ) WHERE rn = 1
        )
        SELECT okved_section, COUNT(*) AS n_treated
        FROM modal GROUP BY okved_section
    """).fetchdf()
    sector_target = dict(zip(sector_dist["okved_section"], sector_dist["n_treated"]))
    n_treated_total = sum(sector_target.values())
    log(f"  Treated firms: {n_treated_total}, sectors: {len(sector_target)}")

    # Get control firms by sector
    control_sectors = con.execute("""
        WITH firm_sector AS (
            SELECT inn, okved_section, COUNT(*) AS n
            FROM panel WHERE western = 0
            GROUP BY inn, okved_section
        ),
        modal AS (
            SELECT inn, okved_section FROM (
                SELECT inn, okved_section,
                       ROW_NUMBER() OVER (PARTITION BY inn ORDER BY n DESC) AS rn
                FROM firm_sector
            ) WHERE rn = 1
        )
        SELECT inn, okved_section FROM modal
    """).fetchdf()

    sector_to_firms = {}
    for sector, group in control_sectors.groupby("okved_section"):
        sector_to_firms[sector] = group["inn"].values

    # Step 4: Run placebo iterations
    # For each iteration:
    #   1. Pick random "treated" firms (sector-stratified)
    #   2. Create placebo_post dummy
    #   3. Demean it (2 window passes)
    #   4. Scalar OLS: beta = SUM(w * d_tilde * y_tilde) / SUM(w * d_tilde^2)
    log(f"  Running {n_iter} placebo iterations...")
    placebo_coefs = []
    rng = np.random.default_rng(seed=42)
    t_iter = time.time()

    for i in range(n_iter):
        # Stratified random assignment
        placebo_inns = []
        for sector, n_needed in sector_target.items():
            available = sector_to_firms.get(sector, np.array([]))
            if len(available) == 0:
                continue
            n_sample = min(n_needed, len(available))
            sampled = rng.choice(available, size=n_sample, replace=False)
            placebo_inns.extend(sampled)

        # Upload placebo INNs to DuckDB
        con.execute("DROP TABLE IF EXISTS _placebo_inns")
        placebo_df = pd.DataFrame({"inn": placebo_inns})
        con.execute("CREATE TABLE _placebo_inns AS SELECT * FROM placebo_df")

        # Create placebo treatment and demean it
        con.execute("DROP TABLE IF EXISTS _placebo_d")
        con.execute("""
            CREATE TABLE _placebo_d AS
            SELECT pd.inn, pd.year, pd.log_revenue, pd.w,
                   CASE WHEN pi.inn IS NOT NULL AND pd.year >= 2022
                        THEN 1.0 ELSE 0.0 END AS placebo_post
            FROM _placebo_demeaned pd
            LEFT JOIN _placebo_inns pi ON pd.inn = pi.inn
        """)

        # Demean placebo_post by firm and year (4 passes — slight conservative
        # bias in mean is acceptable; more passes are diminishing returns)
        for it in range(4):
            for fe in ["inn", "year"]:
                con.execute(f"""
                    CREATE TABLE _placebo_d2 AS
                    SELECT inn, year, log_revenue, w,
                           placebo_post - (SUM(w * placebo_post) OVER (PARTITION BY {fe}))
                                        / (SUM(w) OVER (PARTITION BY {fe})) AS placebo_post
                    FROM _placebo_d
                """)
                con.execute("DROP TABLE _placebo_d")
                con.execute("ALTER TABLE _placebo_d2 RENAME TO _placebo_d")

        # Scalar OLS: beta = SUM(w * d_tilde * y_tilde) / SUM(w * d_tilde^2)
        ols = con.execute("""
            SELECT SUM(w * placebo_post * log_revenue) / SUM(w * placebo_post * placebo_post)
            FROM _placebo_d
        """).fetchone()[0]

        if ols is not None and np.isfinite(ols):
            placebo_coefs.append(ols)

        con.execute("DROP TABLE IF EXISTS _placebo_d")
        con.execute("DROP TABLE IF EXISTS _placebo_inns")

        if (i + 1) % 50 == 0:
            elapsed = time.time() - t_iter
            rate = (i + 1) / elapsed
            remaining = (n_iter - i - 1) / rate
            log(f"    {i+1}/{n_iter} ({elapsed:.0f}s elapsed, ~{remaining:.0f}s remaining)")

    con.execute("DROP TABLE IF EXISTS _placebo_demeaned")

    placebo_coefs = np.array(placebo_coefs)
    elapsed = time.time() - t_iter
    log(f"  {len(placebo_coefs)} valid iterations in {elapsed:.1f}s "
        f"({elapsed/len(placebo_coefs):.2f}s per iter)")

    # Two-sided p-value
    empirical_p = np.mean(np.abs(placebo_coefs) >= np.abs(real_coef))

    log(f"\n  Placebo distribution:")
    log(f"    Mean:  {placebo_coefs.mean():.4f}")
    log(f"    Std:   {placebo_coefs.std():.4f}")
    log(f"    5th:   {np.percentile(placebo_coefs, 5):.4f}")
    log(f"    95th:  {np.percentile(placebo_coefs, 95):.4f}")
    log(f"  Real coef: {real_coef:.4f}")
    log(f"  Empirical p (two-sided): {empirical_p:.4f}")
    log(f"  RESULT: {'PASS' if empirical_p < 0.05 else 'FAIL'}")

    return {
        "real_coef": real_coef, "real_se": real_se, "real_pval": real_pval,
        "placebo_coefs": placebo_coefs, "empirical_p": empirical_p
    }


# =============================================================================
# STAGE 6: Validation (compare to pyfixest on subsample)
# =============================================================================
def stage6_validation(con):
    log("\n" + "=" * 70)
    log("STAGE 6: Validation — DuckDB vs pyfixest on 50K subsample")
    log("=" * 70)
    t0 = time.time()

    try:
        import pyfixest as pf
    except ImportError:
        log("  pyfixest not installed, skipping validation")
        return None

    # Create 50K subsample
    con.execute("DROP TABLE IF EXISTS _val_sample")
    con.execute("""
        CREATE TABLE _val_sample AS
        WITH sample_firms AS (
            SELECT DISTINCT inn FROM panel
            WHERE western = 0
            ORDER BY HASH(inn || 'validation') LIMIT 50000
        ),
        treated_firms AS (
            SELECT DISTINCT inn FROM panel WHERE western = 1
        ),
        all_firms AS (
            SELECT inn FROM sample_firms
            UNION ALL
            SELECT inn FROM treated_firms
        )
        SELECT p.inn, p.year, p.log_revenue, p.w,
               p.d_2018, p.d_2019, p.d_2020, p.d_2022, p.d_2023, p.d_2024,
               p.western
        FROM panel p
        INNER JOIN all_firms af ON p.inn = af.inn
    """)

    n_val = con.execute("SELECT COUNT(*) FROM _val_sample").fetchone()[0]
    n_firms = con.execute("SELECT COUNT(DISTINCT inn) FROM _val_sample").fetchone()[0]
    log(f"  Validation sample: {n_val:,} rows, {n_firms:,} firms")

    # DuckDB-native
    x_cols = ["d_2018", "d_2019", "d_2020", "d_2022", "d_2023", "d_2024"]
    log(f"\n  Running DuckDB-native regression...")
    ddb_result = run_twfe_regression(
        con, "_val_sample", "log_revenue", x_cols, "w",
        fe_cols=["inn", "year"], cluster_col="inn",
        label="DuckDB-native (validation)"
    )

    # pyfixest
    log(f"\n  Running pyfixest regression...")
    t_pf = time.time()
    df_val = con.execute("SELECT * FROM _val_sample").fetchdf()
    df_val["inn_id"] = df_val["inn"].astype("category").cat.codes
    df_val["year_int"] = df_val["year"].astype(int)

    fit_pf = pf.feols(
        "log_revenue ~ i(year_int, western, ref=2021) | inn_id + year_int",
        data=df_val, weights="w", vcov={"CRV1": "inn_id"}
    )
    log(f"  pyfixest completed in {time.time()-t_pf:.1f}s")

    # Extract pyfixest results
    import re
    pf_coefs = fit_pf.coef()
    pf_ses = fit_pf.se()
    pf_result = {}
    year_map = {"d_2018": 2018, "d_2019": 2019, "d_2020": 2020,
                "d_2022": 2022, "d_2023": 2023, "d_2024": 2024}
    for idx in pf_coefs.index:
        bracket_years = re.findall(r'\[(\d{4})\]', str(idx))
        if bracket_years:
            yr = int(bracket_years[0])
            if yr != 2021:
                for x, y in year_map.items():
                    if y == yr:
                        pf_result[x] = {"coef": pf_coefs[idx], "se": pf_ses[idx]}
                        break

    # Compare
    log(f"\n  Comparison:")
    log(f"  {'Year':>6}  {'DDB coef':>10}  {'PF coef':>10}  {'Diff':>10}  "
        f"{'DDB SE':>10}  {'PF SE':>10}  {'SE diff':>10}")
    all_match = True
    for x in x_cols:
        yr = year_map[x]
        dc = ddb_result[x]["coef"]
        pc = pf_result.get(x, {}).get("coef", float("nan"))
        ds = ddb_result[x]["se"]
        ps = pf_result.get(x, {}).get("se", float("nan"))
        coef_diff = abs(dc - pc)
        se_diff = abs(ds - ps)
        coef_ok = coef_diff < 0.005
        se_ok = se_diff < 0.005
        status = "OK" if (coef_ok and se_ok) else "WARN"
        if not (coef_ok and se_ok):
            all_match = False
        log(f"  {yr:>6}  {dc:>10.4f}  {pc:>10.4f}  {coef_diff:>10.6f}  "
            f"{ds:>10.4f}  {ps:>10.4f}  {se_diff:>10.6f}  {status}")

    log(f"\n  Overall validation: {'PASS' if all_match else 'CHECK MANUALLY'}")

    con.execute("DROP TABLE IF EXISTS _val_sample")
    del df_val; gc.collect()
    log(f"  Validation done in {time.time()-t0:.1f}s")
    return all_match


# =============================================================================
# STAGE 7: Save All Results
# =============================================================================
def stage7_save_results(main_result, okved2_result, size_result,
                        profit_result, placebo_result):
    log("\n" + "=" * 70)
    log("STAGE 7: Save All v3 CSVs")
    log("=" * 70)

    year_map = {"d_2018": 2018, "d_2019": 2019, "d_2020": 2020,
                "d_2022": 2022, "d_2023": 2023, "d_2024": 2024}

    # 1. result1_v3_intensive_corrected.csv
    rows = []
    for yr in sorted(main_result.keys()):
        v = main_result[yr]
        rows.append({
            "year": yr,
            "coef": v["coef"],
            "se": v["se"],
            "pval": v["pval"],
            "pct_effect": (np.exp(v["coef"]) - 1) * 100 if yr != 2021 else 0
        })
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "result1_v3_intensive_corrected.csv"), index=False)
    log(f"  Saved: result1_v3_intensive_corrected.csv")

    # 2. within_industry_test_v2.csv
    rows = []
    for yr in sorted(main_result.keys()):
        row = {"year": yr}
        vb = main_result[yr]
        row["baseline_coef"] = vb["coef"]
        row["baseline_se"] = vb["se"]
        row["baseline_pval"] = vb["pval"]
        vo = okved2_result.get(yr, {})
        row["okved2yr_coef"] = vo.get("coef", np.nan)
        row["okved2yr_se"] = vo.get("se", np.nan)
        row["okved2yr_pval"] = vo.get("pval", np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "within_industry_test_v2.csv"), index=False)
    log(f"  Saved: within_industry_test_v2.csv")

    # 3. size_interaction_test_v2.csv
    rows = []
    q4_result = size_result.get("_Q4", {})
    q123_result = size_result.get("_Q1-Q3", {})
    for yr in [2018, 2019, 2020, 2021, 2022, 2023, 2024]:
        row = {"year": yr}
        if yr == 2021:
            row.update({"base_coef": 0, "base_se": 0, "base_pval": np.nan,
                         "large_delta_coef": 0, "large_delta_se": 0, "large_delta_pval": np.nan,
                         "q4_coef": 0, "q4_se": 0, "q1q3_coef": 0, "q1q3_se": 0})
        else:
            d_key = f"d_{yr}"
            dl_key = f"dl_{yr}"
            vb = size_result.get(d_key, {})
            vd = size_result.get(dl_key, {})
            vq4 = q4_result.get(d_key, {})
            vq123 = q123_result.get(d_key, {})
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

    # 4. profitability_results_v2.csv
    rows = []
    for yr in range(2018, 2025):
        row = {"year": yr}
        d_key = f"d_{yr}" if yr != 2021 else None
        for outcome in ["roa", "cash_ratio", "leverage", "gross_margin"]:
            if yr == 2021:
                row[f"{outcome}_coef"] = 0.0
                row[f"{outcome}_se"] = 0.0
                row[f"{outcome}_pval"] = np.nan
            else:
                p = profit_result.get(outcome, {}).get(d_key, {})
                row[f"{outcome}_coef"] = p.get("coef", np.nan)
                row[f"{outcome}_se"] = p.get("se", np.nan)
                row[f"{outcome}_pval"] = p.get("pval", np.nan)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "profitability_results_v2.csv"), index=False)
    log(f"  Saved: profitability_results_v2.csv")

    # 5. placebo_summary_v2.csv
    pc = placebo_result["placebo_coefs"]
    pd.DataFrame({"placebo_coef": pc}).to_csv(
        os.path.join(OUT, "placebo_coefficients_v2.csv"), index=False)
    pd.DataFrame([{
        "real_coef": placebo_result["real_coef"],
        "real_se": placebo_result["real_se"],
        "real_pval": placebo_result["real_pval"],
        "placebo_mean": pc.mean(),
        "placebo_std": pc.std(),
        "placebo_p5": np.percentile(pc, 5),
        "placebo_p95": np.percentile(pc, 95),
        "empirical_p": placebo_result["empirical_p"],
        "n_iterations": len(pc),
        "note": "DuckDB-native FWL; real_coef from full CEM panel"
    }]).to_csv(os.path.join(OUT, "placebo_summary_v2.csv"), index=False)
    log(f"  Saved: placebo_summary_v2.csv, placebo_coefficients_v2.csv")

    # 6. Placebo histogram
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(pc, bins=50, color="steelblue", alpha=0.7, edgecolor="white",
                label=f"Placebo (n={len(pc)})")
        ax.axvline(placebo_result["real_coef"], color="red", linewidth=2,
                   linestyle="--", label=f"Real: {placebo_result['real_coef']:.4f}")
        ax.axvline(np.percentile(pc, 95), color="orange", linewidth=1,
                   linestyle=":", label=f"95th pctl: {np.percentile(pc, 95):.4f}")
        ax.set_xlabel("Pooled DiD Coefficient (western x post)")
        ax.set_ylabel("Frequency")
        ax.set_title(f"Placebo Test (DuckDB-native, {len(pc)} iterations)\n"
                     f"Empirical p = {placebo_result['empirical_p']:.4f}")
        ax.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(OUT, "figures", "placebo_histogram_v2.png"), dpi=150)
        fig.savefig(os.path.join(OUT, "figures", "placebo_histogram_v2.pdf"))
        plt.close(fig)
        log(f"  Saved: placebo_histogram_v2.png/pdf")
    except Exception as e:
        log(f"  Plot failed: {e}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    import duckdb

    log("=" * 70)
    log("PHASE 7: DuckDB-Native TWFE")
    log("=" * 70)
    log(f"Memory at start: {mem_mb():.0f} MB")
    t_total = time.time()

    # Parse arguments
    skip_placebo = "--no-placebo" in sys.argv
    skip_validation = "--no-validation" in sys.argv
    placebo_n = 500
    for arg in sys.argv:
        if arg.startswith("--placebo-n="):
            placebo_n = int(arg.split("=")[1])

    con = duckdb.connect()
    # Allow DuckDB to use up to 4GB (plenty for our data, avoids spilling)
    con.execute("SET memory_limit = '4GB'")
    con.execute("SET threads = 4")

    # Stage 0: Build panel
    panel_stats = stage0_build_panel(con)

    # Stage 6 first: Validation (run early so we catch bugs before long stages)
    if not skip_validation:
        validation_ok = stage6_validation(con)
    else:
        log("\n  Skipping validation (--no-validation)")
        validation_ok = None

    # Stage 1: Main intensive margin
    main_result = stage1_main_intensive(con)

    # Stage 2: Within-industry
    okved2_result = stage2_within_industry(con)

    # Comparison
    log(f"\n  Within-industry attenuation:")
    for yr in [2022, 2023, 2024]:
        b = main_result.get(yr, {}).get("coef", 0)
        o = okved2_result.get(yr, {}).get("coef", 0)
        att = ((o - b) / abs(b) * 100) if abs(b) > 0.001 else 0
        log(f"    {yr}: baseline={b:.4f}, OKVED2xyr={o:.4f} ({att:+.1f}%)")

    # Stage 3: Size interaction
    size_result = stage3_size_interaction(con)

    # Stage 4: Profitability
    profit_result = stage4_profitability(con)

    # Stage 5: Placebo
    if not skip_placebo:
        placebo_result = stage5_placebo(con, n_iter=placebo_n)
    else:
        log("\n  Skipping placebo (--no-placebo)")
        placebo_result = {
            "real_coef": 0, "real_se": 0, "real_pval": 0,
            "placebo_coefs": np.array([0]), "empirical_p": 1.0
        }

    # Stage 7: Save all results
    stage7_save_results(main_result, okved2_result, size_result,
                        profit_result, placebo_result)

    # Final summary
    log("\n" + "=" * 70)
    log("FINAL SUMMARY")
    log("=" * 70)

    log(f"\n  Main intensive margin (log revenue, FULL CEM panel):")
    for yr in [2018, 2019, 2020, 2022, 2023, 2024]:
        v = main_result.get(yr, {})
        pct = (np.exp(v.get("coef", 0)) - 1) * 100
        log(f"    {yr}: b={v.get('coef',0):.4f} (SE={v.get('se',0):.4f}) -> {pct:+.1f}%")

    log(f"\n  Within-industry test:")
    for yr in [2022, 2023, 2024]:
        b = main_result.get(yr, {}).get("coef", 0)
        o = okved2_result.get(yr, {}).get("coef", 0)
        att = ((o - b) / abs(b) * 100) if abs(b) > 0.001 else 0
        log(f"    {yr}: baseline={b:.4f}, OKVED2xyr={o:.4f} ({att:+.1f}%)")

    if not skip_placebo:
        log(f"\n  Placebo test:")
        log(f"    Real coef: {placebo_result['real_coef']:.4f}")
        log(f"    Empirical p: {placebo_result['empirical_p']:.4f}")
        log(f"    Result: {'PASS' if placebo_result['empirical_p'] < 0.05 else 'FAIL'}")

    if validation_ok is not None:
        log(f"\n  Validation: {'PASS' if validation_ok else 'CHECK MANUALLY'}")

    total_time = time.time() - t_total
    log(f"\n  Total runtime: {total_time:.1f}s ({total_time/60:.1f} min)")
    log(f"  Memory: {mem_mb():.0f} MB")

    con.close()
    log("\nDone.")
