"""JCE Comment 2: selection into sanctions (PSM, entropy balancing, SMD diagnostics, overlap).

Population: firms filing in 2021 with revenue > 0 and assets > 0.
  Treated = Western-designated INNs (test1_vintage_split.csv).
  Control pool = random 100,000 non-designated firms (deterministic hash draw).
2021 covariates: log revenue, log assets, ROA, leverage, log(1+cash), age, OKVED section, region.
Methods:
  raw   : unweighted pool
  CEM   : original design (rebuilt), weights from data/derived/cem_rebuild.csv
  PSM   : logit propensity score; 1:5 nearest neighbour with replacement, exact on OKVED section,
          caliper 0.2 x SD(logit score); unmatched treated dropped
  EB    : entropy balancing (Hainmueller 2012) on means and variances of continuous covariates plus
          section shares
Outputs: balance table (SMD before/after), overlap figure, and the baseline revenue DiD under each weighting.
"""
import os

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402  (paths; override with environment variables)


GLOB = C.RFSD_GLOB
Y21 = C.RFSD_2021
TREATED = C.TREATED_CSV
CEM = (C.DERIVED / "cem_rebuild.csv").as_posix()
OUT = str(C.OUT)
POOL_N = 100_000
rng = np.random.default_rng(2026)

con = duckdb.connect()
con.execute("SET memory_limit='4GB'; SET threads=4;")
con.execute(f"""CREATE TABLE tr AS SELECT DISTINCT LPAD(CAST(inn AS VARCHAR),10,'0') inn
               FROM read_csv_auto('{TREATED}', types={{'inn':'VARCHAR'}})""")
base = con.execute(f"""
WITH b AS (
  SELECT r.inn, r.okved_section AS sec, COALESCE(r.region,'NA') AS region, r.age,
         r.line_2110 AS rev, r.line_1600 AS assets, r.line_2400 AS ni, r.line_1250 AS cash,
         COALESCE(r.line_1400,0)+COALESCE(r.line_1500,0) AS debt,
         (t.inn IS NOT NULL)::INT AS treated
  FROM read_parquet('{Y21}') r LEFT JOIN tr t USING (inn)
  WHERE r.filed=1 AND r.line_2110>0 AND r.line_1600>0 AND r.okved_section IS NOT NULL
        AND LENGTH(r.inn)=10)
SELECT * FROM b WHERE treated=1
UNION ALL
(SELECT * FROM b WHERE treated=0 ORDER BY HASH(inn || 'pool'), inn LIMIT {POOL_N})
""").df()

base = base.sort_values("inn").reset_index(drop=True)  # fixed row order (matters for nearest-neighbour ties)
base["log_rev"] = np.log(base.rev)
base["log_assets"] = np.log(base.assets)
base["roa"] = base.ni / base.assets
base["leverage"] = base.debt / base.assets
base["log_cash"] = np.log1p(base.cash.clip(lower=0).fillna(0))
base["age"] = base.age.fillna(base.age.median())
for v in ["roa", "leverage"]:
    lo, hi = base[v].quantile([0.01, 0.99])
    base[v] = base[v].clip(lo, hi).fillna(base[v].median())
CONT = ["log_rev", "log_assets", "roa", "leverage", "log_cash", "age"]
SUFFIX = ""
if os.environ.get("EXCL_REV") == "1":  # variant: propensity/EB without 2021 revenue (base-year outcome)
    CONT = ["log_assets", "roa", "leverage", "log_cash", "age"]
    SUFFIX = "_norev"
print(f"Pool: {base.treated.sum():,} treated, {(1 - base.treated).sum():,} controls")

# ---- propensity score ------------------------------------------------------------------------------
top_regions = base.region.value_counts().index[:40]
base["region_g"] = np.where(base.region.isin(top_regions), base.region, "other")
X = pd.concat([base[CONT], pd.get_dummies(base.sec, prefix="sec", drop_first=True, dtype=float),
               pd.get_dummies(base.region_g, prefix="reg", drop_first=True, dtype=float)], axis=1)
Xs = (X - X.mean()) / X.std().replace(0, 1)
lr = LogisticRegression(C=1e4, max_iter=5000).fit(Xs, base.treated)
base["ps"] = lr.predict_proba(Xs)[:, 1]
base["lps"] = np.log(base.ps / (1 - base.ps))

# ---- PSM: 1:5 NN within section, caliper 0.2 SD(logit) ----------------------------------------------
cal = 0.2 * base.lps.std()
w_psm = pd.Series(0.0, index=base.index)
matched_t = 0
for sec, g in base.groupby("sec"):
    t, c = g[g.treated == 1], g[g.treated == 0]
    if len(t) == 0 or len(c) == 0:
        continue
    k = min(5, len(c))
    nn = NearestNeighbors(n_neighbors=k).fit(c[["lps"]])
    dist, idx = nn.kneighbors(t[["lps"]])
    for i, ti in enumerate(t.index):
        ok = dist[i] <= cal
        if ok.sum() == 0:
            continue
        matched_t += 1
        w_psm[ti] = 1.0
        for j in idx[i][ok]:
            w_psm[c.index[j]] += 1.0 / ok.sum()
base["w_psm"] = w_psm
print(f"PSM: {matched_t:,} of {base.treated.sum():,} treated matched; "
      f"{(base.w_psm[base.treated == 0] > 0).sum():,} distinct controls used")

# ---- entropy balancing (means + variances of continuous covariates, section shares) ----------------
secd = pd.get_dummies(base.sec, prefix="sec", dtype=float)
secd = secd.loc[:, secd[base.treated == 1].sum() > 0]
M = pd.concat([base[CONT], base[CONT] ** 2, secd], axis=1)
Mc = M[base.treated == 0].values
target = M[base.treated == 1].mean().values
mu, sd = Mc.mean(0), Mc.std(0) + 1e-9
Z = (Mc - mu) / sd
tz = (target - mu) / sd


def dual(lam):
    a = Z @ lam
    amax = a.max()
    return amax + np.log(np.exp(a - amax).sum()) - lam @ tz


def grad(lam):
    a = Z @ lam
    w = np.exp(a - a.max())
    w /= w.sum()
    return Z.T @ w - tz


opt = minimize(dual, np.zeros(Z.shape[1]), jac=grad, method="BFGS", options={"maxiter": 2000, "gtol": 1e-8})
a = Z @ opt.x
wc = np.exp(a - a.max())
wc = wc / wc.sum() * base.treated.sum()
base["w_eb"] = 0.0
base.loc[base.treated == 1, "w_eb"] = 1.0
base.loc[base.treated == 0, "w_eb"] = wc
print(f"Entropy balancing converged: {opt.success}; max |gradient| {np.abs(grad(opt.x)).max():.2e}; "
      f"effective N controls {wc.sum() ** 2 / (wc ** 2).sum():,.0f}")

# ---- CEM weights for the same 2021 firms ------------------------------------------------------------
cem = pd.read_csv(CEM, dtype={"inn": str})
base = base.merge(cem[["inn", "cem_weight"]], on="inn", how="left")
base["w_cem"] = base.cem_weight.fillna(0.0)
# CEM controls are not all in the random pool; build CEM balance on the CEM sample itself
cem_bal = con.execute(f"""
SELECT r.inn, c.western AS treated, c.cem_weight AS w_cem, r.line_2110 AS rev, r.line_1600 AS assets,
       r.line_2400 AS ni, r.line_1250 AS cash, COALESCE(r.line_1400,0)+COALESCE(r.line_1500,0) AS debt, r.age
FROM read_parquet('{Y21}') r JOIN read_csv_auto('{CEM}', types={{'inn':'VARCHAR'}}) c USING (inn)
WHERE r.filed=1 AND r.line_2110>0 AND r.line_1600>0
""").df()
cem_bal["log_rev"] = np.log(cem_bal.rev)
cem_bal["log_assets"] = np.log(cem_bal.assets)
cem_bal["roa"] = (cem_bal.ni / cem_bal.assets).clip(*base.roa.quantile([0, 1]))
cem_bal["leverage"] = (cem_bal.debt / cem_bal.assets).clip(*base.leverage.quantile([0, 1]))
cem_bal["log_cash"] = np.log1p(cem_bal.cash.clip(lower=0).fillna(0))
cem_bal["age"] = cem_bal.age.fillna(base.age.median())
cem_bal["roa"] = cem_bal.roa.fillna(base.roa.median())
cem_bal["leverage"] = cem_bal.leverage.fillna(base.leverage.median())


def smd(df, w, v):
    t = df[df.treated == 1]
    c = df[(df.treated == 0) & (w[df.treated == 0] > 0)]
    wt = w[t.index]
    wcx = w[c.index]
    mt = np.average(t[v], weights=wt)
    mc = np.average(c[v], weights=wcx)
    pooled = np.sqrt((df.loc[df.treated == 1, v].var() + df.loc[df.treated == 0, v].var()) / 2)
    return (mt - mc) / pooled


bal = []
ones = pd.Series(1.0, index=base.index)
for v in CONT:
    bal.append({"variable": v,
                "raw": smd(base, ones, v),
                "CEM": smd(cem_bal, cem_bal.w_cem, v),
                "PSM": smd(base, base.w_psm, v),
                "EB": smd(base, base.w_eb, v)})
bal = pd.DataFrame(bal)
bal.to_csv(os.path.join(OUT, f"06_balance_smd{SUFFIX}.csv"), index=False)
print("\nStandardised mean differences (2021), target |SMD| < 0.10:")
print(bal.round(3).to_string(index=False))

# ---- overlap figure ----------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
bins = np.linspace(base.lps.min(), base.lps.max(), 60)
for ax, (lab, w) in zip(axes, [("Before matching", ones), ("After PSM (weighted)", base.w_psm)]):
    for tval, col, name in [(0, "#8a8a8a", "Not designated"), (1, "#b2182b", "Designated")]:
        m = (base.treated == tval) & (w > 0)
        ax.hist(base.lps[m], bins=bins, weights=w[m], density=True, alpha=0.55, color=col, label=name)
    ax.set_title(lab)
    ax.set_xlabel("Logit propensity score (2021 characteristics)")
axes[0].set_ylabel("Density")
axes[0].legend(frameon=False)
fig.tight_layout()
base[["inn", "treated", "sec", "lps", "w_psm", "w_eb"]].to_parquet(
    os.path.join(OUT, f"06_propensity_scores{SUFFIX}.parquet"), index=False)
cs = base[(base.lps >= base.lps[base.treated == 1].min()) & (base.lps <= base.lps[base.treated == 0].max())]
print(f"\nCommon support: {cs.treated.sum():,} of {base.treated.sum():,} treated inside control support")

# ---- outcome regressions under each weighting --------------------------------------------------------
keep = base[(base.w_psm > 0) | (base.w_eb > 1e-6) | (base.treated == 1)][["inn", "treated", "w_psm", "w_eb"]]
con.register("keep", keep)
panel = con.execute(f"""
SELECT r.inn, CAST(r.year AS INTEGER) AS year, LN(r.line_2110) AS log_revenue
FROM read_parquet('{GLOB}', hive_partitioning=true) r JOIN keep USING (inn)
WHERE r.year BETWEEN 2018 AND 2024 AND r.filed=1 AND r.line_2110>0
""").df().merge(keep, on="inn")
panel["w_post"] = panel.treated * (panel.year >= 2022)
panel["w_trend"] = panel.treated * (panel.year - 2021)
cem_panel = pd.read_parquet(os.path.join(C.DERIVED, "panel_rebuild.parquet"),
                            columns=["inn", "year", "western", "cem_weight", "filed", "revenue"])
cem_panel = cem_panel[(cem_panel.year.between(2018, 2024)) & (cem_panel.filed == 1) & (cem_panel.revenue > 0)].copy()
cem_panel["log_revenue"] = np.log(cem_panel.revenue)
cem_panel["treated"] = cem_panel.western
cem_panel["w_post"] = cem_panel.treated * (cem_panel.year >= 2022)
cem_panel["w_trend"] = cem_panel.treated * (cem_panel.year - 2021)

rows = []
for name, d, w in [("CEM (paper design)", cem_panel, "cem_weight"),
                   ("PSM 1:5, caliper", panel[panel.w_psm > 0], "w_psm"),
                   ("Entropy balancing", panel[panel.w_eb > 1e-6], "w_eb")]:
    for spec, rhs in [("linear trend", "w_post + w_trend"), ("no trend", "w_post")]:
        f = pf.feols(f"log_revenue ~ {rhs} | inn + year", data=d, weights=w, vcov={"CRV1": "inn"})
        rows.append({"method": name, "spec": spec, "coef": f.coef()["w_post"], "se": f.se()["w_post"],
                     "pval": f.pvalue()["w_post"], "nobs": f._N,
                     "n_treated": d.loc[d.treated == 1, "inn"].nunique(),
                     "n_control": d.loc[d.treated == 0, "inn"].nunique()})
    es = pf.feols("log_revenue ~ i(year, treated, ref=2021) | inn + year", data=d, weights=w,
                  vcov={"CRV1": "inn"})
    t = es.tidy().reset_index()
    t["method"] = name
    t.to_csv(os.path.join(OUT, f"06_event_study_{name.split()[0].lower()}{SUFFIX}.csv"), index=False)
    print(f"\nEvent study, {name}:")
    print(t[["Coefficient", "Estimate", "Std. Error"]].round(3).to_string(index=False))

res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, f"06_selection_did{SUFFIX}.csv"), index=False)
print("\nBaseline revenue DiD by weighting method:")
print(res.round(4).to_string(index=False))
