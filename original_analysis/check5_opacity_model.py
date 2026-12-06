"""Check 5b: Predict who goes dark — linear probability model (no sklearn needed)."""
import gc, os, warnings
import numpy as np
import pandas as pd
import pyfixest as pf
warnings.filterwarnings('ignore')
os.chdir('/home/steppen0mad/Desktop/Paper.ru')

pdf = pd.read_parquet('analysis_panel.parquet')
sanc = pd.read_parquet('sanctioned_firms.parquet')

# ── Build went_dark indicator ─────────────────────────────────
t21 = pdf.loc[(pdf['sanctioned_western'] == 1) & (pdf['year'] == 2021)].copy()
t24 = pdf.loc[(pdf['sanctioned_western'] == 1) & (pdf['year'] == 2024),
              ['inn', 'filed']].rename(columns={'filed': 'filed_2024'})
m = t21.merge(t24, on='inn', how='left')
m['filed_2024'] = m['filed_2024'].fillna(0)
m['went_dark'] = (m['filed_2024'] == 0).astype(float)

# Merge n_western_lists from sanctioned_firms.parquet
sanc_info = sanc[['inn', 'n_western_lists']].drop_duplicates('inn')
m = m.merge(sanc_info, on='inn', how='left')
m['n_western_lists'] = m['n_western_lists'].fillna(0)

# ── OKVED section dummies ─────────────────────────────────────
if 'sector_bin' in m.columns:
    m['okved_section'] = m['sector_bin']
elif 'okved' in m.columns:
    m['okved_section'] = m['okved'].str[:1]
else:
    m['okved_section'] = 'X'

# Top sections only (combine small ones into "Other")
top_sections = m['okved_section'].value_counts()
top_sections = top_sections[top_sections >= 20].index.tolist()
m['okved_top'] = m['okved_section'].where(m['okved_section'].isin(top_sections), 'Other')

print("=" * 65)
print("OPACITY PREDICTION: Who goes dark?")
print("=" * 65)
print(f"\nSample: {len(m)} sanctioned firms with 2021 data")
print(f"Went dark by 2024: {int(m['went_dark'].sum())} ({m['went_dark'].mean():.1%})")

# ── Linear probability model (OLS, no FE needed — cross-section) ──
# Standardize continuous vars for interpretability
for v in ['log_assets', 'roa', 'leverage', 'n_western_lists']:
    if v in m.columns:
        m[f'{v}_z'] = (m[v] - m[v].mean()) / m[v].std()

# Model 1: Just size
print("\n--- Model 1: Size only ---")
m1 = m.dropna(subset=['log_assets', 'went_dark']).copy()
import statsmodels.api as sm
X1 = sm.add_constant(m1['log_assets'])
y1 = m1['went_dark']
res1 = sm.OLS(y1, X1).fit(cov_type='HC1')
print(f"  log_assets: coef={res1.params['log_assets']:.4f} (p={res1.pvalues['log_assets']:.4f})")
print(f"  Interpretation: 1 log-point increase in assets → {res1.params['log_assets']:.1%} higher dark probability")
print(f"  N={int(res1.nobs)}, R²={res1.rsquared:.3f}")

# Model 2: Full specification
print("\n--- Model 2: Full specification ---")
m2 = m.dropna(subset=['log_assets', 'roa', 'leverage', 'went_dark']).copy().reset_index(drop=True)
cont_vars = ['log_assets', 'roa', 'leverage', 'n_western_lists']
cont_vars = [v for v in cont_vars if v in m2.columns and m2[v].notna().sum() > 10]

# Create design matrix with aligned indices
X2 = m2[cont_vars].copy()
sector_dums = pd.get_dummies(m2['okved_top'], prefix='sec', drop_first=True).astype(float)
X2 = pd.concat([X2, sector_dums], axis=1)
X2 = sm.add_constant(X2)
y2 = m2['went_dark']

res2 = sm.OLS(y2, X2).fit(cov_type='HC1')
print(f"\n  {'Variable':25s} {'Coef':>10s} {'SE':>10s} {'p':>8s}")
print("  " + "-" * 56)
for v in cont_vars:
    c = res2.params[v]
    se = res2.bse[v]
    p = res2.pvalues[v]
    sig = '***' if p < .01 else '**' if p < .05 else '*' if p < .10 else ''
    print(f"  {v:25s} {c:+10.4f} {se:10.4f} {p:8.4f} {sig}")

# Show sector effects if significant
print(f"\n  Sector effects (relative to base):")
for v in res2.params.index:
    if v.startswith('sec_') and res2.pvalues[v] < 0.10:
        print(f"    {v:25s} {res2.params[v]:+10.4f} (p={res2.pvalues[v]:.3f})")

print(f"\n  N={int(res2.nobs)}, R²={res2.rsquared:.3f}")

# ── Dark rate by n_western_lists ──────────────────────────────
print("\n--- Dark rate by number of Western sanctions lists ---")
if 'n_western_lists' in m.columns:
    bins = [0, 1, 2, 3, 5, 100]
    labels = ['1 list', '2 lists', '3 lists', '4-5 lists', '6+ lists']
    m['list_bin'] = pd.cut(m['n_western_lists'], bins=bins, labels=labels, right=True)
    lt = m.groupby('list_bin', observed=True)['went_dark'].agg(['sum', 'count', 'mean'])
    lt.columns = ['Dark', 'Total', 'Rate']
    for b, row in lt.iterrows():
        print(f"  {b:12s}  {int(row['Dark']):4d}/{int(row['Total']):4d}  = {row['Rate']:.1%}")

# ── Dark rate by sector ───────────────────────────────────────
print("\n--- Dark rate by sector ---")
st = m.groupby('okved_section', observed=True)['went_dark'].agg(['sum', 'count', 'mean'])
st.columns = ['Dark', 'Total', 'Rate']
st = st[st['Total'] >= 10].sort_values('Rate', ascending=False)
for s, row in st.iterrows():
    print(f"  {s:5s}  {int(row['Dark']):4d}/{int(row['Total']):4d}  = {row['Rate']:.1%}")

# ── Save results ──────────────────────────────────────────────
opacity_results = {
    'total_treated_2021': len(m),
    'went_dark': int(m['went_dark'].sum()),
    'dark_rate': float(m['went_dark'].mean()),
    'log_assets_coef': float(res1.params['log_assets']),
    'log_assets_pval': float(res1.pvalues['log_assets']),
    'full_model_r2': float(res2.rsquared),
    'model_vars': cont_vars,
}
import json
with open('check5_opacity_results.json', 'w') as f:
    json.dump(opacity_results, f, indent=2)

print("\nResults saved to check5_opacity_results.json")
