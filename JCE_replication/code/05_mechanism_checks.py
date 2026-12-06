"""Follow-up checks on Comment 1 (JCE revision, Dec 2026).

Check A (spillover): did DOMESTIC non-sanctioned firms grow faster in divisions where foreign firms left?
  Sample A1: matched control firms that were not foreign-owned in 2021 (CEM controls).
  Sample A2: 5% random sample (hash) of ALL domestic RFSD firms filing with revenue>0 in 2021.
  log_rev ~ Post x E | firm FE + OKVED section x year FE   (E varies across divisions within section)
  plus event-study by year x E.
Check B (finer timing): time-varying "space vacated" V_st = 2021 revenue of firms foreign-owned in 2021
  that in year t are no longer foreign-owned or no longer file with revenue, / division 2021 revenue
  (V_st = 0 for t <= 2021).
  B1 sanctioned vs control:  log_rev ~ W*V_st + W*Post + W*Trend | firm FE + OKVED2 x year FE
  B2 domestic spillover:     log_rev ~ V_st | firm FE + section x year FE   (A1 and A2 samples)
E and V are in raw shares (0-1); coefficients are per 10 percentage points of exposure (scaled by 0.1).
"""
import os

import duckdb
import numpy as np
import pandas as pd
import pyfixest as pf
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402  (paths; override with environment variables)


GLOB = C.RFSD_GLOB
OUT = str(C.OUT)
FOREIGN = "('22','23','27','31','32','33','34','35')"
SC = 0.1  # report effects per 10 pp of exposure

con = duckdb.connect()
con.execute("SET memory_limit='4GB'; SET threads=4;")

# ---- time-varying vacated share by division ------------------------------------------------------
vac = con.execute(f"""
WITH f21 AS (
  SELECT inn, LEFT(okved,2) AS okved2, line_2110 AS rev, okfc IN {FOREIGN} AS frgn
  FROM read_parquet('{GLOB}', hive_partitioning=true)
  WHERE year=2021 AND filed=1 AND line_2110>0 AND okved IS NOT NULL),
tot AS (SELECT okved2, SUM(rev) AS rev21 FROM f21 GROUP BY 1),
later AS (
  SELECT inn, CAST(year AS INTEGER) AS year, okfc IN {FOREIGN} AS frgn_t
  FROM read_parquet('{GLOB}', hive_partitioning=true)
  WHERE year BETWEEN 2022 AND 2025 AND filed=1 AND line_2110>0),
yrs AS (SELECT * FROM (VALUES (2022),(2023),(2024),(2025)) t(year))
SELECT f.okved2, y.year,
       SUM(CASE WHEN COALESCE(l.frgn_t,false)=false THEN f.rev ELSE 0 END)/ANY_VALUE(t.rev21) AS vacated
FROM f21 f CROSS JOIN yrs y
LEFT JOIN later l ON l.inn=f.inn AND l.year=y.year
JOIN tot t USING (okved2)
WHERE f.frgn
GROUP BY 1,2
""").df()
vac.to_csv(os.path.join(OUT, "05_vacated_by_division_year.csv"), index=False)
expo = pd.read_csv(os.path.join(OUT, "04_sector_exposure.csv"), dtype={"okved2": str})


def add_vacated(d):
    d = d.merge(vac, on=["okved2", "year"], how="left")
    d["vacated"] = d.vacated.fillna(0.0)
    d.loc[d.year <= 2021, "vacated"] = 0.0
    return d


rows = []


def store(check, sample, f, terms):
    for t in terms:
        rows.append({"check": check, "sample": sample, "term": t, "coef": f.coef()[t],
                     "se": f.se()[t], "pval": f.pvalue()[t], "nobs": f._N})


# ---- samples ---------------------------------------------------------------------------------------
p = pd.read_parquet(os.path.join(C.DERIVED, "panel_rebuild.parquet"),
                    columns=["inn", "year", "western", "cem_weight", "filed", "revenue", "okved", "okfc"])
k21 = p[p.year == 2021].dropna(subset=["okved"]).drop_duplicates("inn")
k21 = k21.assign(okved2=k21.okved.str[:2], sec=None, frgn21=k21.okfc.isin(
    ["22", "23", "27", "31", "32", "33", "34", "35"]))[["inn", "okved2", "frgn21"]]
s = p[(p.year.between(2018, 2024)) & (p.filed == 1) & (p.revenue > 0)].merge(k21, on="inn")
s = s.merge(expo[["okved2", "sec", "foreign_share_2021", "foreign_exit_21_23"]], on="okved2", how="left")
s["log_revenue"] = np.log(s.revenue)
s["post"] = (s.year >= 2022).astype(int)
s = add_vacated(s)

a1 = s[(s.western == 0) & (~s.frgn21)].copy()

a2 = con.execute(f"""
WITH base AS (
  SELECT inn, LEFT(okved,2) AS okved2 FROM read_parquet('{GLOB}', hive_partitioning=true)
  WHERE year=2021 AND filed=1 AND line_2110>0 AND okved IS NOT NULL
    AND NOT (okfc IN {FOREIGN}) AND HASH(inn || 'spill') % 20 = 0)
SELECT r.inn, CAST(r.year AS INTEGER) AS year, b.okved2, r.line_2110 AS revenue
FROM read_parquet('{GLOB}', hive_partitioning=true) r JOIN base b USING (inn)
WHERE r.year BETWEEN 2018 AND 2024 AND r.filed=1 AND r.line_2110>0
""").df()
a2 = a2.merge(expo[["okved2", "sec", "foreign_share_2021", "foreign_exit_21_23"]], on="okved2", how="left")
a2["log_revenue"] = np.log(a2.revenue)
a2["post"] = (a2.year >= 2022).astype(int)
a2 = add_vacated(a2)
print(f"A1 matched domestic controls: {a1.inn.nunique():,} firms; A2 random domestic sample: {a2.inn.nunique():,} firms")

# ---- Check A: spillover with fixed exposure ---------------------------------------------------------
for name, d, w in [("A1_matched_controls", a1, "cem_weight"), ("A2_random_domestic_5pct", a2, None)]:
    d = d.dropna(subset=["sec"]).copy()
    d["secy"] = d.sec + "_" + d.year.astype(str)
    for e in ["foreign_share_2021", "foreign_exit_21_23"]:
        d["post_E"] = d.post * d[e] / SC
        f = pf.feols("log_revenue ~ post_E | inn + secy", data=d, weights=w, vcov={"CRV1": "okved2"})
        store(f"A_spillover_{e}", name, f, ["post_E"])
        for y in [2018, 2019, 2020, 2022, 2023, 2024]:
            d[f"E_{y}"] = (d.year == y) * d[e] / SC
        f = pf.feols("log_revenue ~ E_2018 + E_2019 + E_2020 + E_2022 + E_2023 + E_2024 | inn + secy",
                     data=d, weights=w, vcov={"CRV1": "okved2"})
        store(f"A_spillover_eventstudy_{e}", name, f, [f"E_{y}" for y in [2018, 2019, 2020, 2022, 2023, 2024]])
    # Check B2: time-varying vacated share
    d["V"] = d.vacated / SC
    f = pf.feols("log_revenue ~ V | inn + secy", data=d, weights=w, vcov={"CRV1": "okved2"})
    store("B2_spillover_vacated_t", name, f, ["V"])

# ---- Check B1: sanctioned vs control with time-varying vacated share ------------------------------
d = s.copy()
d["o2y"] = d.okved2 + "_" + d.year.astype(str)
d["w_post"] = d.western * d.post
d["w_trend"] = d.western * (d.year - 2021)
d["w_V"] = d.western * d.vacated / SC
for rhs, lab in [("w_post + w_V + w_trend", "B1_W_x_vacated_t_trend"), ("w_post + w_V", "B1_W_x_vacated_t_notrend")]:
    for cl in ["inn", "okved2"]:
        f = pf.feols(f"log_revenue ~ {rhs} | inn + o2y", data=d, weights="cem_weight", vcov={"CRV1": cl})
        store(f"{lab}_cl_{cl}", "matched_panel", f, ["w_post", "w_V"])

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "05_mechanism_checks.csv"), index=False)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))
print("\nMean vacated share (division average) by year:")
print(vac.groupby("year").vacated.describe()[["mean", "50%", "max"]].round(3).to_string())
