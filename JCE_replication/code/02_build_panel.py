"""Rebuild the matched panel from public inputs (JCE revision, Dec 2026).

Design of the original paper (Section 4.2):
  - treated = Western-designated INNs (test1_vintage_split.csv, 4,734 INNs)
  - CEM on OKVED section x 2021 total-asset decile (deciles within section)
  - keep strata with >=1 treated and >=1 control
  - up to 30 controls per treated firm per stratum (deterministic hash draw, seed below)
  - CEM weights: treated 1; control n_treated_cell / n_control_sampled_cell
Panel covers 2014-2025 (all firm-years of matched firms, filers and non-filers).

Output: data/derived/panel_rebuild.parquet, data/derived/cem_rebuild.csv, plus a log.
"""
import os
import time

import duckdb
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402  (paths; override with environment variables)


GLOB = C.RFSD_GLOB
Y2021 = C.RFSD_2021
TREATED = C.TREATED_CSV
OUTDIR = str(C.DERIVED)
os.makedirs(OUTDIR, exist_ok=True)
SEED = "jce2026"
RATIO = 30

t0 = time.time()
con = duckdb.connect()
con.execute("SET memory_limit='4GB'; SET threads=4;")
con.execute(f"SET temp_directory='{os.path.join(OUTDIR, 'duckdb_tmp').replace(chr(92), '/')}'")

con.execute(f"""
CREATE TABLE treated AS
SELECT DISTINCT LPAD(CAST(inn AS VARCHAR), 10, '0') AS inn, wave, intensity, n_western_lists
FROM read_csv_auto('{TREATED}', types={{'inn':'VARCHAR'}})
""")
print("Treated INNs in list:", con.execute("SELECT COUNT(*) FROM treated").fetchone()[0])

n_in_rfsd = con.execute(f"""
SELECT COUNT(DISTINCT r.inn) FROM read_parquet('{GLOB}', hive_partitioning=true) r
JOIN treated t USING (inn) WHERE r.year BETWEEN 2018 AND 2024
""").fetchone()[0]
print("Treated INNs found in RFSD 2018-2024:", n_in_rfsd)

# 2021 base: firms with positive total assets
con.execute(f"""
CREATE TABLE base AS
SELECT r.inn, r.okved_section, r.line_1600 AS assets_2021,
       (t.inn IS NOT NULL) AS treated
FROM read_parquet('{Y2021}') r
LEFT JOIN treated t USING (inn)
WHERE LENGTH(r.inn) = 10 AND r.line_1600 > 0 AND r.okved_section IS NOT NULL
""")
con.execute("""
CREATE TABLE base_bin AS
SELECT *, NTILE(10) OVER (PARTITION BY okved_section ORDER BY assets_2021, inn) AS asset_decile
FROM base
""")
print("2021 base firms:", con.execute("SELECT COUNT(*), SUM(treated::INT) FROM base_bin").fetchone())

con.execute(f"""
CREATE TABLE cells AS
SELECT okved_section, asset_decile,
       SUM(treated::INT) AS n_t, SUM((NOT treated)::INT) AS n_c
FROM base_bin GROUP BY 1, 2 HAVING n_t >= 1 AND n_c >= 1
""")
con.execute(f"""
CREATE TABLE ctrl_ranked AS
SELECT b.inn, b.okved_section, b.asset_decile, c.n_t, c.n_c,
       ROW_NUMBER() OVER (PARTITION BY b.okved_section, b.asset_decile
                          ORDER BY HASH(b.inn || '{SEED}'), b.inn) AS rk
FROM base_bin b JOIN cells c USING (okved_section, asset_decile)
WHERE NOT b.treated
""")
con.execute(f"""
CREATE TABLE cem AS
WITH ctrl AS (
  SELECT inn, okved_section, asset_decile, n_t,
         LEAST(n_c, {RATIO} * n_t) AS n_c_s
  FROM ctrl_ranked WHERE rk <= {RATIO} * n_t
)
SELECT inn, okved_section, asset_decile, 0 AS western,
       CAST(n_t AS DOUBLE) / n_c_s AS cem_weight FROM ctrl
UNION ALL
SELECT b.inn, b.okved_section, b.asset_decile, 1 AS western, 1.0 AS cem_weight
FROM base_bin b JOIN cells c USING (okved_section, asset_decile) WHERE b.treated
""")
print("CEM matched (treated, controls):",
      con.execute("SELECT SUM(western), SUM(1-western) FROM cem").fetchone())
con.execute(f"COPY cem TO '{os.path.join(OUTDIR, 'cem_rebuild.csv').replace(chr(92), '/')}' (HEADER)")

out = os.path.join(OUTDIR, "panel_rebuild.parquet").replace("\\", "/")
con.execute(f"""
COPY (
SELECT r.inn, CAST(r.year AS INTEGER) AS year, c.western, c.cem_weight,
       c.okved_section AS okved_section_2021, c.asset_decile,
       r.okved, r.okved_section, r.okfc, r.okopf, r.region, r.age, r.filed,
       r.line_2110 AS revenue, r.line_2120 AS cogs, r.line_2200 AS op_profit,
       r.line_2300 AS pretax_profit, r.line_2400 AS net_income,
       r.line_1600 AS assets, r.line_1100 AS noncurrent_assets, r.line_1150 AS fixed_assets,
       r.line_1250 AS cash, r.line_1300 AS equity, r.line_1400 AS lt_liab, r.line_1500 AS st_liab
FROM read_parquet('{GLOB}', hive_partitioning=true) r
JOIN cem c USING (inn)
) TO '{out}' (FORMAT PARQUET)
""")
s = con.execute(f"""
SELECT COUNT(*), COUNT(DISTINCT inn),
       COUNT(DISTINCT CASE WHEN western=1 THEN inn END),
       SUM(CASE WHEN year BETWEEN 2018 AND 2024 AND filed=1 AND revenue>0 THEN 1 ELSE 0 END)
FROM read_parquet('{out}')
""").fetchone()
print(f"Panel rows {s[0]:,}; firms {s[1]:,}; treated firms {s[2]:,}; "
      f"main-sample obs (2018-24, filed, revenue>0) {s[3]:,}")
print(f"Done in {time.time() - t0:.0f}s")
