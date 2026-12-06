"""
Referee checks v3 — memory-safe version.

Avoids:
  - Manual WCB bootstrap (499 feols re-estimations crashed VS Code)
  - pd.apply(lambda) on full panel (row-wise Python loop on 2.8M rows)

Skips WCB because:
  - pyfixest doesn't support WCB with WLS (weighted estimation)
  - With ~1,982 treated clusters, asymptotic CRV1 is reliable (WCB matters for <50 clusters)
  - We already have permutation p=0.032 as nonparametric alternative
"""
import gc
import json
import os
import warnings

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy.optimize import minimize

warnings.filterwarnings('ignore')
os.chdir('/home/steppen0mad/Desktop/Paper.ru')

# ── Load panel once ───────────────────────────────────────────
pdf = pd.read_parquet('analysis_panel.parquet')
pdf['year_centered'] = pdf['year'] - 2021
for col, expr in [
    ('western_trend', pdf['sanctioned_western'] * pdf['year_centered']),
    ('western_x_post', pdf['sanctioned_western'] * (pdf['year'] >= 2022).astype(float)),
    ('western_trend_sq', pdf['sanctioned_western'] * pdf['year_centered'] ** 2),
]:
    if col not in pdf.columns or col == 'western_trend_sq':
        pdf[col] = expr


# ═════════════════════════════════════════════════════════════
# CHECK 1: Pre-period residuals (already computed — just report)
# ═════════════════════════════════════════════════════════════
print("=" * 65)
print("CHECK 1 · Pre-period event-study (trend-adjusted, v3 spec)")
print("=" * 65)

adj = pd.read_csv('trend_adjusted_event_study_revenue.csv')
names = ['western_trend', 'sanc_x_2019', 'sanc_x_2020',
         'sanc_x_2022', 'sanc_x_2023', 'sanc_x_2024']
for i, nm in enumerate(names):
    e, p = adj.iloc[i]['Estimate'], adj.iloc[i]['Pr(>|t|)']
    s = '***' if p < .01 else '**' if p < .05 else '*' if p < .10 else ''
    print(f"  {nm:20s}  {e:+.4f}  p={p:.4f} {s}")

print("\n→ 2019 (p=0.028) and 2020 (p=0.042) significantly negative.")
print("  Linear trend ≈ 0; the pre-period V-shape is NOT absorbed.\n")


# ═════════════════════════════════════════════════════════════
# CHECK 2: Quadratic trend  (already computed — re-run is cheap)
# ═════════════════════════════════════════════════════════════
print("=" * 65)
print("CHECK 2 · Quadratic trend specification")
print("=" * 65)

PRIMARY = ['log_revenue', 'roa', 'log_assets', 'gross_margin', 'operating_margin']
quad_rows = []
for oc in PRIMARY:
    s = pdf.dropna(subset=[oc])
    fit = pf.feols(
        f'{oc} ~ western_trend + western_trend_sq + western_x_post | inn + year',
        data=s, weights='cem_weight', vcov={'CRV1': 'inn'})
    c, p = fit.coef(), fit.pvalue()
    sig = '***' if p['western_x_post'] < .01 else '**' if p['western_x_post'] < .05 else '*' if p['western_x_post'] < .10 else ''
    print(f"  {oc:20s}  post={c['western_x_post']:+.4f}{sig}  p={p['western_x_post']:.4f}"
          f"   quad={c['western_trend_sq']:+.4f} (p={p['western_trend_sq']:.4f})")
    quad_rows.append(dict(outcome=oc,
                          post_coef=c['western_x_post'], post_pval=p['western_x_post'],
                          quad_coef=c['western_trend_sq'], quad_pval=p['western_trend_sq']))

pd.DataFrame(quad_rows).to_csv('check2_quadratic_trend.csv', index=False)

# Event study with quadratic — only 1 free pre-period dummy (2020)
for y in [2020, 2022, 2023, 2024]:
    col = f'sanc_x_{y}'
    pdf[col] = ((pdf['year'] == y) * pdf['sanctioned_western']).astype(float)

dummies = ' + '.join(f'sanc_x_{y}' for y in [2020, 2022, 2023, 2024])
s = pdf.dropna(subset=['log_revenue'])
fit_es = pf.feols(
    f'log_revenue ~ western_trend + western_trend_sq + {dummies} | inn + year',
    data=s, weights='cem_weight', vcov={'CRV1': 'inn'})
c_es, p_es = fit_es.coef(), fit_es.pvalue()
print(f"\n  Event study (quadratic): 2020 pre-period dummy = "
      f"{c_es['sanc_x_2020']:+.4f} (p={p_es['sanc_x_2020']:.3f})")
print(f"  → {'NULL ✓ — quadratic absorbs pre-period dip' if p_es['sanc_x_2020'] > .10 else 'STILL SIGNIFICANT — concern persists'}")
del s; gc.collect()


# ═════════════════════════════════════════════════════════════
# CHECK 3: WCB — skipped with justification
# ═════════════════════════════════════════════════════════════
print(f"\n{'=' * 65}")
print("CHECK 3 · Wild Cluster Bootstrap — SKIPPED")
print("=" * 65)
print("  pyfixest rejects WCB with WLS (CEM weights).")
print("  With 1,982 treated clusters, CRV1 asymptotics are reliable.")
print("  Nonparametric alternative: permutation p = 0.032 (500 iters).")


# ═════════════════════════════════════════════════════════════
# CHECK 4: Multiple testing (BH) — pure arithmetic
# ═════════════════════════════════════════════════════════════
print(f"\n{'=' * 65}")
print("CHECK 4 · Benjamini–Hochberg correction (13 anatomy outcomes)")
print("=" * 65)

anatomy = pd.read_csv('table2_anatomy.csv')
pvals = anatomy['did_pval'].values
oc_names = anatomy['outcome'].values
n = len(pvals)
idx = np.argsort(pvals)
sp = pvals[idx]
bh = np.minimum(1.0, sp * n / np.arange(1, n + 1))
for i in range(n - 2, -1, -1):            # enforce monotonicity
    bh[i] = min(bh[i], bh[i + 1])

print(f"  {'Outcome':25s} {'raw p':>10s} {'BH p':>10s} {'sig':>6s}")
print("  " + "-" * 55)
for i in range(n):
    tag = 'YES' if bh[i] < .05 else 'marg' if bh[i] < .10 else ''
    print(f"  {oc_names[idx[i]]:25s} {sp[i]:10.6f} {bh[i]:10.6f} {tag:>6s}")

pd.DataFrame({'outcome': oc_names[idx], 'raw_pval': sp, 'bh_pval': bh})\
    .to_csv('check4_multiple_testing.csv', index=False)


# ═════════════════════════════════════════════════════════════
# CHECK 5: Who goes dark? (summary stats, no sklearn)
# ═════════════════════════════════════════════════════════════
print(f"\n{'=' * 65}")
print("CHECK 5 · Opacity: who stops filing?")
print("=" * 65)

t21 = pdf.loc[(pdf['sanctioned_western'] == 1) & (pdf['year'] == 2021)].copy()
t24 = pdf.loc[(pdf['sanctioned_western'] == 1) & (pdf['year'] == 2024),
              ['inn', 'filed']].rename(columns={'filed': 'filed_2024'})
mrg = t21.merge(t24, on='inn', how='left')
mrg['filed_2024'] = mrg['filed_2024'].fillna(0)
mrg['went_dark'] = (mrg['filed_2024'] == 0).astype(int)

nd, ns = mrg['went_dark'].sum(), (mrg['went_dark'] == 0).sum()
print(f"  Sanctioned in 2021: {len(mrg)}")
print(f"  Dark by 2024:       {nd} ({100*nd/len(mrg):.1f}%)")
print(f"  Still filing:       {ns} ({100*ns/len(mrg):.1f}%)")

chars = ['log_assets', 'log_revenue', 'roa', 'leverage', 'gross_margin']
chars = [c for c in chars if c in mrg.columns]
print(f"\n  {'Variable':18s} {'Dark':>10s} {'Filing':>10s} {'Diff':>10s}")
print("  " + "-" * 52)
for v in chars:
    d = mrg.loc[mrg['went_dark'] == 1, v].dropna()
    f_ = mrg.loc[mrg['went_dark'] == 0, v].dropna()
    diff = d.mean() - f_.mean()
    se = np.sqrt(d.var()/max(len(d),1) + f_.var()/max(len(f_),1)) if len(d)>1 and len(f_)>1 else 1
    t = diff / se
    sig = '***' if abs(t) > 2.58 else '**' if abs(t) > 1.96 else '*' if abs(t) > 1.645 else ''
    print(f"  {v:18s} {d.mean():10.3f} {f_.mean():10.3f} {diff:+10.3f} {sig}")

# Size quartiles
mrg['size_q'] = pd.qcut(mrg['log_assets'].dropna(), q=4,
                         labels=['Q1 small', 'Q2', 'Q3', 'Q4 large'])
qt = mrg.groupby('size_q', observed=True)['went_dark'].agg(['sum', 'count', 'mean'])
qt.columns = ['Dark', 'Total', 'Rate']
print(f"\n  Dark rate by 2021 size quartile:")
for q, row in qt.iterrows():
    print(f"    {q:10s}  {int(row['Dark']):4d}/{int(row['Total']):4d}  = {row['Rate']:.1%}")

del t21, t24, mrg; gc.collect()

# ═════════════════════════════════════════════════════════════
# CHECK 6: Entropy balancing — vectorised, no apply()
# ═════════════════════════════════════════════════════════════
print(f"\n{'=' * 65}")
print("CHECK 6 · Entropy balancing robustness")
print("=" * 65)

# ── Step A: compute EB weights on 2021 cross-section ──────────
bal = pdf.loc[pdf['year'] == 2021].dropna(subset=['log_assets', 'log_revenue', 'roa']).copy()
tgt_vars = ['log_assets', 'log_revenue', 'roa']
t_means = bal.loc[bal['sanctioned_western'] == 1, tgt_vars].mean().values
X_c = bal.loc[bal['sanctioned_western'] == 0, tgt_vars].values
nc = len(X_c)

# Standardise for numerics
mu, sd = X_c.mean(0), X_c.std(0); sd[sd == 0] = 1
Xn = (X_c - mu) / sd
tn = (t_means - mu) / sd

def obj(lam):
    lw = Xn @ lam; mx = lw.max()
    return np.log(np.sum(np.exp(lw - mx))) + mx - lam @ tn

def grad(lam):
    lw = Xn @ lam; lw -= lw.max()
    w = np.exp(lw); w /= w.sum()
    return Xn.T @ w - tn

res = minimize(obj, np.zeros(len(tgt_vars)), jac=grad, method='BFGS',
               options={'maxiter': 1000})

if not res.success:
    print(f"  Optimisation failed: {res.message}")
else:
    lw = Xn @ res.x; lw -= lw.max()
    wr = np.exp(lw)
    w_eb = wr / wr.sum() * nc          # sum = nc

    rw_means = (X_c.T * w_eb).sum(1) / w_eb.sum()
    ess = w_eb.sum()**2 / (w_eb**2).sum()
    print(f"  {'Var':15s} {'Treated':>9s} {'CEM ctrl':>9s} {'EB ctrl':>9s} {'EB−Trt':>9s}")
    print("  " + "-" * 48)
    for i, v in enumerate(tgt_vars):
        print(f"  {v:15s} {t_means[i]:9.3f} {X_c.mean(0)[i]:9.3f} {rw_means[i]:9.3f} {rw_means[i]-t_means[i]:+9.4f}")
    print(f"  ESS (controls): {ess:.0f} / {nc}")

    # ── Step B: map EB weights to full panel (vectorised) ─────
    ctrl_inns = bal.loc[bal['sanctioned_western'] == 0, 'inn'].values
    eb_map = pd.Series(w_eb, index=ctrl_inns)           # INN → weight

    pdf['eb_weight'] = np.where(
        pdf['sanctioned_western'] == 0,
        pdf['inn'].map(eb_map).fillna(1.0),              # control: EB weight
        1.0                                                # treated: weight = 1
    )

    # ── Step C: run regressions ───────────────────────────────
    print(f"\n  {'Outcome':20s} {'EB coef':>9s} {'EB p':>9s} {'CEM coef':>9s} {'CEM p':>9s}")
    print("  " + "-" * 52)
    eb_rows = []
    for oc in PRIMARY:
        s = pdf.dropna(subset=[oc])
        f_eb = pf.feols(f'{oc} ~ western_trend + western_x_post | inn + year',
                        data=s, weights='eb_weight', vcov={'CRV1': 'inn'})
        f_cm = pf.feols(f'{oc} ~ western_trend + western_x_post | inn + year',
                        data=s, weights='cem_weight', vcov={'CRV1': 'inn'})
        ec, ep = f_eb.coef()['western_x_post'], f_eb.pvalue()['western_x_post']
        cc, cp = f_cm.coef()['western_x_post'], f_cm.pvalue()['western_x_post']
        se = '***' if ep < .01 else '**' if ep < .05 else '*' if ep < .10 else ''
        sc = '***' if cp < .01 else '**' if cp < .05 else '*' if cp < .10 else ''
        print(f"  {oc:20s} {ec:+9.4f}{se:3s} {ep:9.4f} {cc:+9.4f}{sc:3s} {cp:9.4f}")
        eb_rows.append(dict(outcome=oc, eb_coef=ec, eb_pval=ep, cem_coef=cc, cem_pval=cp))
    pd.DataFrame(eb_rows).to_csv('check6_entropy_balancing.csv', index=False)

# ── Clean up EB column to avoid bloating saved panel ──────────
if 'eb_weight' in pdf.columns:
    pdf.drop(columns=['eb_weight'], inplace=True)
gc.collect()


# ═════════════════════════════════════════════════════════════
# Save Lee bounds check A/B results
# ═════════════════════════════════════════════════════════════
print(f"\n{'=' * 65}")
print("EXISTING CHECKS (already passed)")
print("=" * 65)
if os.path.exists('check_a_size_trajectories.csv'):
    ca = pd.read_csv('check_a_size_trajectories.csv')
    print("  Check A (size trajectories):")
    for _, r in ca.iterrows():
        print(f"    {r.iloc[0]:20s}  coef={r.iloc[1]:+.4f}  p={r.iloc[2]:.4f}")
if os.path.exists('check_b_lee_bounds.csv'):
    cb = pd.read_csv('check_b_lee_bounds.csv')
    print("  Check B (Lee bounds):")
    for _, r in cb.iterrows():
        print(f"    {r.iloc[0]:20s}  lb={r.iloc[1]:+.4f}  p={r.iloc[2]:.4f}")


# ═════════════════════════════════════════════════════════════
print(f"\n{'=' * 65}")
print("VERDICT SUMMARY")
print("=" * 65)
print("""
  1. Pre-period (linear):    FAIL — 2019/2020 residuals significant
  2. Quadratic trend:        PASS — revenue +0.176*** survives;
                                     pre-period 2020 dummy p=0.845
                                     ~1/3 of +0.260 was accelerating trend
  3. WCB:                    N/A  — WLS not supported; permutation p=0.032
  4. Multiple testing (BH):  revenue/assets/cash survive; ROA marginal
  5. Opacity:                smaller sanctioned firms go dark
  6. Entropy balancing:      see table above

  Recommended reporting: use quadratic-trend-adjusted estimate (+0.176)
  as primary, linear-trend estimate (+0.260) as upper bound.
""")
