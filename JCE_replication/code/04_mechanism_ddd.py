"""JCE Comment 1: direct test of competitive reallocation (Sanctioned x Post x Foreign Exposure).

Sector exposure measures (computed on the FULL RFSD population, filed firms with revenue > 0):
  E1 foreign_share_2021  : 2021 revenue share of foreign-owned + joint Russian-foreign firms
                           (OKFS codes 22, 23, 27, 31-35), by OKVED 2-digit division.
  E2 foreign_exit_21_23  : realised foreign exit = 2021 revenue of firms foreign-owned in 2021 that by
                           2023 are no longer foreign-owned or no longer file with revenue, as a share of
                           the division's 2021 revenue ("space vacated").
  E3 kse_exit_share      : KSE #LeaveRussia revenue in Russia of companies with status Exit Completed or
                           Withdrawal, mapped to OKVED sections with the KSE->OKVED crosswalk
                           (weights: draft / primary-only / equal split), divided by section revenue 2021 in USD.
Regression (2018-2024, filed, revenue>0, CEM weights):
  log_rev ~ W*Post + W*Post*E + W*Trend + W*Trend*E | firm FE + OKVED2 x year FE
E is standardised (mean 0, SD 1 across matched firms), so W*Post*E = extra effect of a 1-SD more exposed sector.
SEs clustered by firm and, as a check, by OKVED 2-digit division (exposure varies at that level).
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
os.makedirs(OUT, exist_ok=True)
FOREIGN = "('22','23','27','31','32','33','34','35')"
RUB_USD_2021 = 73.65  # CBR average 2021; RFSD money is in thousand RUB

con = duckdb.connect()
con.execute("SET memory_limit='4GB'; SET threads=4;")

# ---- E1, E2 by OKVED 2-digit (and section) on the full population ------------------------------
sec = con.execute(f"""
WITH r21 AS (
  SELECT inn, LEFT(okved,2) AS okved2, okved_section AS sec, line_2110 AS rev, okfc IN {FOREIGN} AS frgn
  FROM read_parquet('{GLOB}', hive_partitioning=true)
  WHERE year=2021 AND filed=1 AND line_2110>0 AND okved IS NOT NULL),
r23 AS (
  SELECT inn, okfc IN {FOREIGN} AS frgn23
  FROM read_parquet('{GLOB}', hive_partitioning=true)
  WHERE year=2023 AND filed=1 AND line_2110>0)
SELECT okved2, ANY_VALUE(sec) AS sec,
       SUM(rev) AS rev2021_th_rub,
       SUM(CASE WHEN frgn THEN rev ELSE 0 END)/SUM(rev) AS foreign_share_2021,
       SUM(CASE WHEN frgn AND COALESCE(r23.frgn23,false)=false THEN rev ELSE 0 END)/SUM(rev) AS foreign_exit_21_23,
       COUNT(*) AS n_firms_2021
FROM r21 LEFT JOIN r23 USING (inn)
GROUP BY okved2
""").df()

# ---- E3 from KSE (section level) ------------------------------------------------------------------
kse = pd.read_csv(C.KSE_CSV)
cw = pd.read_csv(C.CROSSWALK)
kse = kse[kse.status.isin(["Exit Completed", "Withdrawal"]) & kse.revenue_rf_musd.notna()].copy()
kse["ind"] = kse.industry.str.split("; ")
kse = kse.explode("ind")
kse["rev"] = kse.revenue_rf_musd / kse.groupby("slug").ind.transform("size")  # split multi-industry firms
kse = kse.merge(cw, left_on="ind", right_on="kse_industry", how="left")

secrev = sec.groupby("sec").rev2021_th_rub.sum() * 1000 / RUB_USD_2021 / 1e6  # USD m
for variant in ["draft", "primary_only", "equal_split"]:
    if variant == "draft":
        w = kse.weight_primary
    elif variant == "primary_only":
        w = pd.Series(1.0, index=kse.index)
    else:
        w = np.where(kse.okved_secondary.notna(), 0.5, 1.0)
    alloc = pd.concat([
        pd.DataFrame({"sec": kse.okved_primary, "rev": kse.rev * w}),
        pd.DataFrame({"sec": kse.okved_secondary, "rev": kse.rev * (1 - np.asarray(w))}).dropna(),
    ]).groupby("sec").rev.sum()
    sec[f"kse_exit_share_{variant}"] = sec.sec.map((alloc / secrev).fillna(0)).fillna(0)

sec.to_csv(os.path.join(OUT, "04_sector_exposure.csv"), index=False)

# ---- panel ------------------------------------------------------------------------------------------
p = pd.read_parquet(os.path.join(C.DERIVED, "panel_rebuild.parquet"),
                    columns=["inn", "year", "western", "cem_weight", "filed", "revenue", "okved"])
ok21 = (p[p.year == 2021].dropna(subset=["okved"]).assign(okved2=lambda d: d.okved.str[:2])
        .drop_duplicates("inn")[["inn", "okved2"]])
s = p[(p.year.between(2018, 2024)) & (p.filed == 1) & (p.revenue > 0)].merge(ok21, on="inn")
s = s.merge(sec.drop(columns=["rev2021_th_rub", "n_firms_2021"]), on="okved2", how="left")
s["log_revenue"] = np.log(s.revenue)
s["post"] = (s.year >= 2022).astype(int)
s["w_post"] = s.western * s.post
s["w_trend"] = s.western * (s.year - 2021)
s["o2y"] = s.okved2 + "_" + s.year.astype(str)

measures = ["foreign_share_2021", "foreign_exit_21_23", "kse_exit_share_draft",
            "kse_exit_share_primary_only", "kse_exit_share_equal_split"]
firm_level = s.drop_duplicates("inn")
rows = []
for e in measures:
    d = s.dropna(subset=[e]).copy()
    mu, sd = firm_level[e].mean(), firm_level[e].std()
    d["E"] = (d[e] - mu) / sd
    d["w_post_E"] = d.w_post * d.E
    d["w_trend_E"] = d.w_trend * d.E
    for trend in [True, False]:
        rhs = "w_post + w_post_E" + (" + w_trend + w_trend_E" if trend else "")
        for cl in ["inn", "okved2"]:
            f = pf.feols(f"log_revenue ~ {rhs} | inn + o2y", data=d, weights="cem_weight",
                         vcov={"CRV1": cl})
            rows.append({"measure": e, "trend": trend, "cluster": cl,
                         "b_w_post": f.coef()["w_post"], "se_w_post": f.se()["w_post"],
                         "b_w_post_E": f.coef()["w_post_E"], "se_w_post_E": f.se()["w_post_E"],
                         "p_w_post_E": f.pvalue()["w_post_E"],
                         "sd_raw_E": sd, "nobs": f._N, "n_sectors": d.okved2.nunique()})

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "04_mechanism_ddd.csv"), index=False)
pd.set_option("display.width", 200)
print(res.round(4).to_string(index=False))

print("\nTop 12 divisions by realised foreign exit 2021-23 (share of 2021 revenue):")
print(sec.sort_values("foreign_exit_21_23", ascending=False)
      [["okved2", "sec", "foreign_share_2021", "foreign_exit_21_23", "kse_exit_share_draft"]]
      .head(12).round(3).to_string(index=False))
print("\nCorrelations across matched firms:")
print(firm_level[measures].corr().round(2).to_string())
