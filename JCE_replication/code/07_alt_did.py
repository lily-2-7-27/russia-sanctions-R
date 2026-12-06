"""JCE Comment 3: alternative DiD estimators (Callaway-Sant'Anna with doubly robust estimation).

Sample: firms filing in 2021 with revenue>0 and assets>0 (as in 06_selection.py):
  treated = Western-designated INNs; controls = random 30,000 never-designated firms (hash draw).
  Balanced panel: firm files with revenue>0 in every year of the window.
Outcome: log revenue. Covariates: 2021 log revenue, log assets, ROA, leverage, log(1+cash), age.
Estimators (csdid, never-treated controls, universal base period = g-1):
  A. main window 2018-2024, common treatment year 2022 (as in the paper): DR, outcome-regression, IPW
  B. extended window 2016-2024 (RFSD now covers 2014+), DR
  C. window 2018-2025 (adds the 2025 RFSD release), DR
  D. staggered timing sensitivity: g = 2022 for 'wave1_2022', 2023 for 'wave2_2023plus'
     (wave = OpenSanctions first-seen proxy, NOT legal designation dates), not-yet-treated controls, DR
"""
import os
import warnings

import duckdb
import numpy as np
import pandas as pd
from csdid.att_gt import ATTgt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402  (paths; override with environment variables)


warnings.filterwarnings("ignore")
GLOB = C.RFSD_GLOB
Y21 = C.RFSD_2021
TREATED = C.TREATED_CSV
OUT = str(C.OUT)
N_CTRL = 30_000

con = duckdb.connect()
con.execute("SET memory_limit='4GB'; SET threads=4;")
con.execute(f"""CREATE TABLE tr AS SELECT LPAD(CAST(inn AS VARCHAR),10,'0') inn, ANY_VALUE(wave) wave
               FROM read_csv_auto('{TREATED}', types={{'inn':'VARCHAR'}}) GROUP BY 1""")
con.execute(f"""
CREATE TABLE firms AS
WITH b AS (
  SELECT r.inn, r.age, r.line_2110 rev, r.line_1600 assets, r.line_2400 ni, r.line_1250 cash,
         COALESCE(r.line_1400,0)+COALESCE(r.line_1500,0) debt, t.wave, (t.inn IS NOT NULL)::INT treated
  FROM read_parquet('{Y21}') r LEFT JOIN tr t USING (inn)
  WHERE r.filed=1 AND r.line_2110>0 AND r.line_1600>0 AND r.okved_section IS NOT NULL AND LENGTH(r.inn)=10)
SELECT * FROM b WHERE treated=1
UNION ALL (SELECT * FROM b WHERE treated=0 ORDER BY HASH(inn || 'csdid'), inn LIMIT {N_CTRL})
""")
f = con.execute("SELECT * FROM firms").df()
f["x_lrev"] = np.log(f.rev)
f["x_lass"] = np.log(f.assets)
f["x_roa"] = (f.ni / f.assets).clip(*(f.ni / f.assets).quantile([0.01, 0.99])).fillna(0)
f["x_lev"] = (f.debt / f.assets).clip(*(f.debt / f.assets).quantile([0.01, 0.99])).fillna(0)
f["x_lcash"] = np.log1p(f.cash.clip(lower=0).fillna(0))
f["x_age"] = f.age.fillna(f.age.median())
XF = "~ x_lrev + x_lass + x_roa + x_lev + x_lcash + x_age"
con.register("fx", f[["inn"]])
ys = con.execute(f"""
SELECT r.inn, CAST(r.year AS INTEGER) AS year, LN(r.line_2110) AS y
FROM read_parquet('{GLOB}', hive_partitioning=true) r JOIN fx USING (inn)
WHERE r.year BETWEEN 2016 AND 2025 AND r.filed=1 AND r.line_2110>0
""").df()


def balanced(y0, y1):
    d = ys[ys.year.between(y0, y1)]
    n = d.groupby("inn").year.nunique()
    d = d[d.inn.isin(n[n == (y1 - y0 + 1)].index)].merge(f, on="inn")
    d = d.sort_values(["inn", "year"]).reset_index(drop=True)  # DuckDB row order is not fixed; sort before numbering firms
    d["id"] = pd.factorize(d.inn)[0] + 1
    return d


def run(d, gcol, est, ctrl="nevertreated"):
    np.random.seed(2026)  # fixes the multiplier-bootstrap draws (csdid uses the global NumPy RNG)
    m = ATTgt(yname="y", tname="year", idname="id", gname=gcol, data=d, xformla=XF,
              control_group=ctrl, panel=True, biters=999, cband=True)
    fit = m.fit(est_method=est, base_period="universal")
    # aggte stores results on the fitted object, so copy each aggregation before running the next
    dyn = dict(fit.aggte(typec="dynamic", na_rm=True).atte)
    simple = dict(fit.aggte(typec="simple", na_rm=True).atte)
    return dyn, simple


def extract(agg):
    a = agg.atte
    return a


rows, dyn_rows = [], []
specs = [("A_2018_2024_dr", 2018, 2024, "dr", "g_common", "nevertreated"),
         ("A_2018_2024_reg", 2018, 2024, "reg", "g_common", "nevertreated"),
         ("A_2018_2024_ipw", 2018, 2024, "ipw", "g_common", "nevertreated"),
         ("B_2016_2024_dr", 2016, 2024, "dr", "g_common", "nevertreated"),
         ("C_2018_2025_dr", 2018, 2025, "dr", "g_common", "nevertreated"),
         ("D_staggered_2018_2024_dr", 2018, 2024, "dr", "g_stag", "notyettreated")]
for name, y0, y1, est, gcol, ctrl in specs:
    d = balanced(y0, y1)
    d["g_common"] = np.where(d.treated == 1, 2022, 0)
    d["g_stag"] = np.where(d.treated == 0, 0, np.where(d.wave == "wave1_2022", 2022, 2023))
    print(f"\n=== {name}: {d[d.treated == 1].inn.nunique():,} treated, "
          f"{d[d.treated == 0].inn.nunique():,} controls, balanced {y0}-{y1}")
    try:
        dyn, simple = run(d, gcol, est, ctrl)
    except Exception as e:  # keep going and report
        print("  FAILED:", repr(e)[:300])
        rows.append({"spec": name, "error": repr(e)[:300]})
        continue
    s = {k: (float(np.ravel(v)[0]) if k in ("overall_att", "overall_se") else v) for k, v in simple.items()}
    dyn["overall_att"] = float(np.ravel(dyn["overall_att"])[0])
    dyn["overall_se"] = float(np.ravel(dyn["overall_se"])[0])
    rows.append({"spec": name, "overall_att": s["overall_att"], "se": s["overall_se"],
                 "n_treated": d[d.treated == 1].inn.nunique(), "n_control": d[d.treated == 0].inn.nunique()})
    dd = dyn
    for e, att, se in zip(dd["egt"], np.ravel(dd["att_egt"]), np.ravel(dd["se_egt"])):
        dyn_rows.append({"spec": name, "event_time": int(e), "att": float(att), "se": float(se),
                         "dyn_overall_att": dd["overall_att"], "dyn_overall_se": dd["overall_se"]})
    print(f"  overall ATT {s['overall_att']:.4f} (SE {s['overall_se']:.4f})")
    print("  event time:", {int(e): round(float(a), 3) for e, a in zip(dd["egt"], dd["att_egt"])})

pd.DataFrame(rows).to_csv(os.path.join(OUT, "07_csdid_overall.csv"), index=False)
pd.DataFrame(dyn_rows).to_csv(os.path.join(OUT, "07_csdid_dynamic.csv"), index=False)
