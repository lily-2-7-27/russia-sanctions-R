"""Check that the rebuilt panel reproduces the paper's baseline (JCE revision, Dec 2026).

Paper (paper_outputs/key_numbers.json, anatomy.log_revenue):
  western_x_post = 0.2604 (SE 0.0396), western_trend = 0.0326, nobs = 330,814
Spec: log revenue ~ W x Post + W x Trend | firm FE + year FE, CEM weights, SE clustered by firm.
Sample: 2018-2024, filed, revenue > 0.
"""
import os

import numpy as np
import pandas as pd
import pyfixest as pf
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402  (paths; override with environment variables)


OUT = str(C.OUT)
os.makedirs(OUT, exist_ok=True)

p = pd.read_parquet(os.path.join(C.DERIVED, "panel_rebuild.parquet"),
                    columns=["inn", "year", "western", "cem_weight", "filed", "revenue", "assets"])
s = p[(p.year.between(2018, 2024)) & (p.filed == 1) & (p.revenue > 0)].copy()
s["log_revenue"] = np.log(s.revenue)
s["post"] = (s.year >= 2022).astype(int)
s["w_post"] = s.western * s.post
s["w_trend"] = s.western * (s.year - 2021)
s["w_trend2"] = s.western * (s.year - 2021) ** 2

rows = []
for name, rhs in [("linear trend (paper baseline)", "w_post + w_trend"),
                  ("quadratic trend", "w_post + w_trend + w_trend2"),
                  ("no trend", "w_post")]:
    f = pf.feols(f"log_revenue ~ {rhs} | inn + year", data=s, weights="cem_weight", vcov={"CRV1": "inn"})
    rows.append({"spec": name, "coef_w_post": f.coef()["w_post"], "se": f.se()["w_post"],
                 "pval": f.pvalue()["w_post"], "nobs": f._N,
                 "n_treated": s.loc[s.western == 1, "inn"].nunique(),
                 "n_control": s.loc[s.western == 0, "inn"].nunique()})

es = pf.feols("log_revenue ~ i(year, western, ref=2021) | inn + year", data=s,
              weights="cem_weight", vcov={"CRV1": "inn"})
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "03_baseline_replication.csv"), index=False)
es.tidy().to_csv(os.path.join(OUT, "03_event_study_rebuild.csv"))

pd.set_option("display.width", 160)
print(res.round(4).to_string(index=False))
print("\nPaper: linear 0.2604 (0.0396), quadratic 0.1756, nobs 330,814")
print("\nEvent study (rebuild), ref = 2021:")
print(es.tidy()[["Estimate", "Std. Error", "Pr(>|t|)"]].round(4).to_string())
