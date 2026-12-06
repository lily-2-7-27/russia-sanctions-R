"""Referee checks: pre-period residuals, quadratic trend, WCB, multiple testing, entropy balancing"""
import pandas as pd
import numpy as np
import pyfixest as pf
import json
import os
import warnings
warnings.filterwarnings('ignore')

os.chdir('/home/steppen0mad/Desktop/Paper.ru')

pdf = pd.read_parquet('analysis_panel.parquet')

# ═══════════════════════════════════════════════════════════════
# CHECK 1: Pre-period event study in trend-adjusted v3
# ═══════════════════════════════════════════════════════════════
print("=" * 70)
print("CHECK 1: Pre-period coefficients (trend-adjusted, no log_assets)")
print("=" * 70)

adj = pd.read_csv('trend_adjusted_event_study_revenue.csv')
names = ['western_trend', 'sanc_x_2019', 'sanc_x_2020', 'sanc_x_2022', 'sanc_x_2023', 'sanc_x_2024']
for i, name in enumerate(names):
    est = adj.iloc[i]['Estimate']
    se = adj.iloc[i]['Std. Error']
    pval = adj.iloc[i]['Pr(>|t|)']
    sig = '***' if pval < 0.01 else ('**' if pval < 0.05 else ('*' if pval < 0.10 else ''))
    print(f"  {name:20s}  coef={est:+.4f}  se={se:.4f}  p={pval:.4f} {sig}")

print()
print("DIAGNOSIS: Pre-period residuals (2019: p=0.028, 2020: p=0.042) are")
print("significantly NEGATIVE after linear trend adjustment.")
print("Pattern: 2018=0 → 2019=-0.06 → 2020=-0.06 → 2021=0 → 2022=+0.19 → 2023=+0.47 → 2024=+0.45")
print("This is a V-shape: dip in 2019-2020 (COVID?) then recovery + sanctions jump.")
print("Linear trend captures ~zero slope; the dip remains as residuals.")

# Also check ROA pre-period
adj_roa = pd.read_csv('trend_adjusted_event_study_roa.csv')
print("\nROA pre-period:")
for i, name in enumerate(names):
    est = adj_roa.iloc[i]['Estimate']
    pval = adj_roa.iloc[i]['Pr(>|t|)']
    sig = '***' if pval < 0.01 else ('**' if pval < 0.05 else ('*' if pval < 0.10 else ''))
    print(f"  {name:20s}  coef={est:+.4f}  p={pval:.4f} {sig}")

# ═══════════════════════════════════════════════════════════════
# CHECK 2: Quadratic trend specification
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 2: Quadratic trend specification")
print("=" * 70)

# Ensure columns exist
pdf['year_centered'] = pdf['year'] - 2021
if 'western_trend' not in pdf.columns:
    pdf['western_trend'] = pdf['sanctioned_western'] * pdf['year_centered']
if 'western_x_post' not in pdf.columns:
    pdf['western_x_post'] = pdf['sanctioned_western'] * (pdf['year'] >= 2022).astype(float)

pdf['western_trend_sq'] = pdf['sanctioned_western'] * (pdf['year_centered'] ** 2)

# --- 2a: Pooled DiD with quadratic trend (revenue) ---
sample_rev = pdf.dropna(subset=['log_revenue']).copy()
fit_quad_rev = pf.feols(
    'log_revenue ~ western_trend + western_trend_sq + western_x_post | inn + year',
    data=sample_rev, weights='cem_weight', vcov={'CRV1': 'inn'}
)
print("\n--- Revenue: linear + quadratic trend + post-treatment ---")
print(fit_quad_rev.summary())

coef_rev = fit_quad_rev.coef()
pval_rev = fit_quad_rev.pvalue()
print(f"\nKEY: western_x_post = {coef_rev['western_x_post']:+.4f} (p={pval_rev['western_x_post']:.6f})")
print(f"     western_trend   = {coef_rev['western_trend']:+.4f} (p={pval_rev['western_trend']:.4f})")
print(f"     western_trend_sq= {coef_rev['western_trend_sq']:+.4f} (p={pval_rev['western_trend_sq']:.4f})")

if pval_rev['western_x_post'] < 0.05:
    print("VERDICT: Revenue effect SURVIVES quadratic trend control.")
else:
    print("VERDICT: Revenue effect COLLAPSES with quadratic trend. PAPER IS IN JEOPARDY.")

# --- 2b: Pooled DiD with quadratic trend (ROA) ---
sample_roa = pdf.dropna(subset=['roa']).copy()
fit_quad_roa = pf.feols(
    'roa ~ western_trend + western_trend_sq + western_x_post | inn + year',
    data=sample_roa, weights='cem_weight', vcov={'CRV1': 'inn'}
)
print("\n--- ROA: linear + quadratic trend + post-treatment ---")
print(fit_quad_roa.summary())
coef_roa = fit_quad_roa.coef()
pval_roa = fit_quad_roa.pvalue()
print(f"\nKEY: western_x_post = {coef_roa['western_x_post']:+.4f} (p={pval_roa['western_x_post']:.6f})")

# --- 2c: All 5 primary outcomes with quadratic ---
print("\n--- All primary outcomes with quadratic trend ---")
primary = ['log_revenue', 'roa', 'log_assets', 'gross_margin', 'operating_margin']
quad_results = []
for outcome in primary:
    s = pdf.dropna(subset=[outcome]).copy()
    fit = pf.feols(
        f'{outcome} ~ western_trend + western_trend_sq + western_x_post | inn + year',
        data=s, weights='cem_weight', vcov={'CRV1': 'inn'}
    )
    c = fit.coef()
    p = fit.pvalue()
    quad_results.append({
        'outcome': outcome,
        'linear_trend': c['western_trend'],
        'quadratic_trend': c['western_trend_sq'],
        'quad_trend_pval': p['western_trend_sq'],
        'post_coef': c['western_x_post'],
        'post_pval': p['western_x_post'],
    })
    sig = '***' if p['western_x_post'] < 0.01 else ('**' if p['western_x_post'] < 0.05 else ('*' if p['western_x_post'] < 0.10 else ''))
    print(f"  {outcome:20s}  post={c['western_x_post']:+.4f}{sig}  p={p['western_x_post']:.4f}  quad_trend={c['western_trend_sq']:+.4f}  quad_p={p['western_trend_sq']:.4f}")

qdf = pd.DataFrame(quad_results)
qdf.to_csv('check2_quadratic_trend.csv', index=False)

# --- 2d: Event study with quadratic (2019-2020 residuals) ---
# With quadratic trend, we can only have 1 free pre-period dummy (4 pre-years - 1 ref - 2 trends = 1)
# Drop 2018 + 2021 as references, include trend + trend_sq + sanc_x_2020. If 2020 dummy is null,
# quadratic trend absorbs the pre-period pattern.
# Actually: 2018 + 2019 + 2020 + 2021 = 4 pre-period years.
# With 2018 and 2021 dropped (=0), and trend + trend_sq using 2 params:
# At 2018 (t=-3): trend×(-3) + trend_sq×9 = 0 (by construction, reference)
# At 2019 (t=-2): trend×(-2) + trend_sq×4 + sanc_x_2019
# At 2020 (t=-1): trend×(-1) + trend_sq×1 + sanc_x_2020
# At 2021 (t=0): 0 (by construction, reference)
# That's 4 params (trend, trend_sq, sanc_2019, sanc_2020) for 4 pre-period observations → exact fit
# So we need to drop one more pre-period dummy. Let's drop 2019 too, keeping only sanc_x_2020.

print("\n--- Revenue event study with quadratic trend ---")
# Include only sanc_x_2020 as pre-period check (drop 2018, 2019, 2021)
for y in [2020, 2022, 2023, 2024]:
    col = f'sanc_x_{y}'
    if col not in pdf.columns:
        pdf[col] = ((pdf['year'] == y) * pdf['sanctioned_western']).astype(float)

dummy_str = ' + '.join([f'sanc_x_{y}' for y in [2020, 2022, 2023, 2024]])
fit_es_quad = pf.feols(
    f'log_revenue ~ western_trend + western_trend_sq + {dummy_str} | inn + year',
    data=sample_rev, weights='cem_weight', vcov={'CRV1': 'inn'}
)
print(fit_es_quad.summary())
c_es = fit_es_quad.coef()
p_es = fit_es_quad.pvalue()
print(f"\nPre-period check (2020 dummy): coef={c_es.get('sanc_x_2020', 'N/A'):.4f}, p={p_es.get('sanc_x_2020', 'N/A'):.4f}")
if p_es.get('sanc_x_2020', 1) > 0.10:
    print("VERDICT: Quadratic trend ABSORBS the pre-period dip. Parallel trends holds after quadratic adjustment.")
else:
    print("VERDICT: Even with quadratic trend, pre-period residuals persist. More investigation needed.")

# ═══════════════════════════════════════════════════════════════
# CHECK 3: Wild Cluster Bootstrap
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 3: Wild Cluster Bootstrap")
print("=" * 70)

# Try pyfixest's wildboottest method
fit_base = pf.feols(
    'log_revenue ~ western_trend + western_x_post | inn + year',
    data=sample_rev, weights='cem_weight', vcov={'CRV1': 'inn'}
)

wcb_pval = None

# Method 1: pyfixest .wildboottest()
try:
    wcb = fit_base.wildboottest(param='western_x_post', reps=999, seed=42)
    print(f"pyfixest WCB result: {wcb}")
    if hasattr(wcb, 'pvalue'):
        wcb_pval = wcb.pvalue
    elif isinstance(wcb, dict) and 'Pr(>|t|)' in wcb:
        wcb_pval = wcb['Pr(>|t|)']
    elif isinstance(wcb, pd.DataFrame):
        print(wcb)
        wcb_pval = wcb.iloc[0]['Pr(>|t|)'] if 'Pr(>|t|)' in wcb.columns else None
    print(f"WCB p-value: {wcb_pval}")
except Exception as e:
    print(f"pyfixest .wildboottest() failed: {e}")

# Method 2: wildboottest package directly
if wcb_pval is None:
    try:
        from wildboottest import wildboottest
        boot = wildboottest(fit_base, param='western_x_post', cluster='inn', B=999, seed=42)
        print(f"wildboottest package result: {boot}")
        if isinstance(boot, dict):
            wcb_pval = boot.get('pvalue', boot.get('Pr(>|t|)', None))
        print(f"WCB p-value: {wcb_pval}")
    except ImportError:
        print("wildboottest package not installed.")
    except Exception as e:
        print(f"wildboottest package failed: {e}")

# Method 3: Manual bootstrap (simplified)
if wcb_pval is None:
    print("\nFalling back to manual Rademacher wild bootstrap...")
    try:
        # Get residuals and original coefficient
        orig_coef = fit_base.coef()['western_x_post']

        # For WCB with firm clusters, we need to:
        # 1. Get residuals under H0 (imposing beta_post = 0)
        fit_h0 = pf.feols(
            'log_revenue ~ western_trend | inn + year',
            data=sample_rev, weights='cem_weight', vcov={'CRV1': 'inn'}
        )
        resid_h0 = fit_h0.resid()

        # 2. For each bootstrap iteration:
        #    - Assign Rademacher weights (+1/-1) to each cluster
        #    - Create y_boot = X*beta_h0 + rademacher * residual
        #    - Re-estimate and collect beta_post
        firms = sample_rev['inn'].values
        unique_firms = np.unique(firms)
        n_firms = len(unique_firms)
        firm_idx = {f: i for i, f in enumerate(unique_firms)}
        firm_map = np.array([firm_idx[f] for f in firms])

        B = 999
        boot_coefs = np.zeros(B)

        # Pre-compute y_h0 = y - resid_h0 (fitted values under H0)
        y_orig = sample_rev['log_revenue'].values
        y_fitted_h0 = y_orig - resid_h0

        for b in range(B):
            np.random.seed(42 + b)
            # Rademacher weights per cluster
            rademacher = np.random.choice([-1, 1], size=n_firms)
            weights_vec = rademacher[firm_map]

            # Bootstrap y
            y_boot = y_fitted_h0 + weights_vec * resid_h0
            boot_data = sample_rev.copy()
            boot_data['log_revenue'] = y_boot

            try:
                fit_b = pf.feols(
                    'log_revenue ~ western_trend + western_x_post | inn + year',
                    data=boot_data, weights='cem_weight', vcov={'CRV1': 'inn'}
                )
                boot_coefs[b] = fit_b.coef()['western_x_post']
            except:
                boot_coefs[b] = np.nan

            if (b + 1) % 100 == 0:
                print(f"  Bootstrap iteration {b+1}/{B}")

        valid = boot_coefs[~np.isnan(boot_coefs)]
        wcb_pval = np.mean(np.abs(valid) >= np.abs(orig_coef))
        print(f"\nManual WCB p-value: {wcb_pval:.4f} (based on {len(valid)} valid iterations)")
        print(f"Original coefficient: {orig_coef:.4f}")
        print(f"Bootstrap distribution: mean={valid.mean():.4f}, sd={valid.std():.4f}")
    except Exception as e:
        print(f"Manual bootstrap failed: {e}")
        import traceback
        traceback.print_exc()

# ═══════════════════════════════════════════════════════════════
# CHECK 4: Multiple testing correction (Benjamini-Hochberg)
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 4: Multiple Testing Correction (Benjamini-Hochberg)")
print("=" * 70)

anatomy = pd.read_csv('table2_anatomy.csv')
pvals = anatomy['did_pval'].values
outcomes_list = anatomy['outcome'].values
n = len(pvals)

# Sort by p-value
sorted_idx = np.argsort(pvals)
sorted_pvals = pvals[sorted_idx]
sorted_outcomes = outcomes_list[sorted_idx]

# BH adjusted p-values
bh_adj = np.zeros(n)
for i in range(n):
    bh_adj[i] = sorted_pvals[i] * n / (i + 1)

# Enforce monotonicity (from bottom)
for i in range(n - 2, -1, -1):
    bh_adj[i] = min(bh_adj[i], bh_adj[i + 1])
bh_adj = np.minimum(bh_adj, 1.0)

print(f"{'Outcome':25s} {'Raw p':>10s} {'BH adj p':>10s} {'Sig(BH<0.05)':>12s}")
print("-" * 60)
for i in range(n):
    sig = 'YES' if bh_adj[i] < 0.05 else ('marginal' if bh_adj[i] < 0.10 else 'no')
    print(f"{sorted_outcomes[i]:25s} {sorted_pvals[i]:10.6f} {bh_adj[i]:10.6f} {sig:>12s}")

mt_results = pd.DataFrame({
    'outcome': sorted_outcomes,
    'raw_pval': sorted_pvals,
    'bh_adjusted_pval': bh_adj,
    'significant_bh_05': bh_adj < 0.05,
})
mt_results.to_csv('check4_multiple_testing.csv', index=False)

# ═══════════════════════════════════════════════════════════════
# CHECK 5: Opacity prediction model
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 5: Who Goes Dark? (Predicting non-filing among sanctioned)")
print("=" * 70)

# Among sanctioned firms, who stops filing by 2024?
treated = pdf[pdf['sanctioned_western'] == 1].copy()
# Get 2021 characteristics
t2021 = treated[treated['year'] == 2021].copy()
# Get 2024 filing status
t2024 = treated[treated['year'] == 2024][['inn', 'filed']].rename(columns={'filed': 'filed_2024'})
merged = t2021.merge(t2024, on='inn', how='left')
merged['went_dark'] = (merged['filed_2024'] == 0).astype(int)
# Also count those who don't appear at all in 2024 (completely gone)
all_treated_inns = t2021['inn'].unique()
inns_in_2024 = treated[treated['year'] == 2024]['inn'].unique()
missing_2024 = set(all_treated_inns) - set(inns_in_2024)
print(f"Sanctioned firms in 2021: {len(all_treated_inns)}")
print(f"Missing entirely from 2024: {len(missing_2024)}")
print(f"In 2024 but not filing: {(merged['went_dark'] == 1).sum()}")
print(f"Still filing in 2024: {(merged['filed_2024'] == 1).sum()}")

# Predict who goes dark using 2021 characteristics
predictors = ['log_revenue', 'log_assets', 'roa', 'leverage', 'gross_margin']
available = [p for p in predictors if p in merged.columns]
pred_data = merged.dropna(subset=available + ['went_dark']).copy()

if len(pred_data) > 50:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = pred_data[available].values
    y = pred_data['went_dark'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_scaled, y)

    print(f"\nLogistic regression (went_dark ~ 2021 characteristics):")
    print(f"{'Variable':20s} {'Coef':>8s} {'Odds Ratio':>12s}")
    print("-" * 42)
    for var, coef in zip(available, lr.coef_[0]):
        print(f"{var:20s} {coef:+8.3f} {np.exp(coef):12.3f}")

    # Size comparison
    dark_mean = pred_data[pred_data['went_dark'] == 1]['log_assets'].mean()
    still_mean = pred_data[pred_data['went_dark'] == 0]['log_assets'].mean()
    print(f"\nMean log_assets (went dark): {dark_mean:.2f}")
    print(f"Mean log_assets (still filing): {still_mean:.2f}")
    print(f"Difference: {dark_mean - still_mean:+.2f}")
    if dark_mean < still_mean:
        print("FINDING: Smaller sanctioned firms are more likely to go dark.")
    else:
        print("FINDING: Larger sanctioned firms are more likely to go dark.")

# ═══════════════════════════════════════════════════════════════
# CHECK 6: Entropy Balancing (if possible)
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("CHECK 6: Entropy Balancing Robustness")
print("=" * 70)

# Simple entropy balancing: reweight controls to match treated moments
# on 2021 log_assets, log_revenue, roa
bal_year = pdf[pdf['year'] == 2021].copy()
bal_year = bal_year.dropna(subset=['log_assets', 'log_revenue', 'roa'])

treated_mask = bal_year['sanctioned_western'] == 1
control_mask = bal_year['sanctioned_western'] == 0

# Target moments (treated means)
target_vars = ['log_assets', 'log_revenue', 'roa']
treated_means = bal_year.loc[treated_mask, target_vars].mean().values

# Entropy balancing via iterative proportional fitting
from scipy.optimize import minimize

X_control = bal_year.loc[control_mask, target_vars].values
n_control = len(X_control)

# Minimize KL divergence from uniform weights subject to moment constraints
# max entropy => min Σ w_i log(w_i) s.t. Σ w_i x_i = target, Σ w_i = 1
def entropy_obj(lam):
    # Dual problem: max -log(Σ exp(λ'x_i)) + λ'target
    log_weights = X_control @ lam
    log_sum_exp = np.log(np.sum(np.exp(log_weights - log_weights.max()))) + log_weights.max()
    return log_sum_exp - lam @ treated_means

def entropy_grad(lam):
    log_weights = X_control @ lam
    log_weights -= log_weights.max()
    w = np.exp(log_weights)
    w /= w.sum()
    return X_control.T @ w - treated_means

try:
    result = minimize(entropy_obj, np.zeros(len(target_vars)), jac=entropy_grad, method='BFGS')
    if result.success:
        log_w = X_control @ result.x
        log_w -= log_w.max()
        w_raw = np.exp(log_w)
        w_ebal = w_raw / w_raw.sum() * n_control  # Normalize so sum = n_control

        # Check balance
        reweighted_means = (X_control.T * w_ebal).sum(axis=1) / w_ebal.sum()
        print("Entropy balancing balance check:")
        print(f"{'Variable':15s} {'Treated':>10s} {'CEM control':>12s} {'EB control':>12s}")
        control_means = X_control.mean(axis=0)
        for i, var in enumerate(target_vars):
            print(f"{var:15s} {treated_means[i]:10.3f} {control_means[i]:12.3f} {reweighted_means[i]:12.3f}")

        # Apply entropy weights to the full panel (assign by inn)
        control_inns = bal_year.loc[control_mask, 'inn'].values
        ebal_dict = dict(zip(control_inns, w_ebal))

        # Create eb_weight column
        pdf_eb = pdf.copy()
        pdf_eb['eb_weight'] = pdf_eb.apply(
            lambda row: ebal_dict.get(row['inn'], 1.0) if row['sanctioned_western'] == 0 else 1.0,
            axis=1
        )
        # Only keep matched firms (those with CEM weight > 0)
        pdf_eb = pdf_eb[pdf_eb['cem_weight'] > 0].copy()

        # Run baseline regression with entropy weights
        sample_eb = pdf_eb.dropna(subset=['log_revenue']).copy()
        fit_eb = pf.feols(
            'log_revenue ~ western_trend + western_x_post | inn + year',
            data=sample_eb, weights='eb_weight', vcov={'CRV1': 'inn'}
        )
        c_eb = fit_eb.coef()
        p_eb = fit_eb.pvalue()
        print(f"\nEntropy-balanced regression:")
        print(f"  log_revenue: coef={c_eb['western_x_post']:+.4f}, p={p_eb['western_x_post']:.6f}")

        # Also ROA
        sample_eb_roa = pdf_eb.dropna(subset=['roa']).copy()
        fit_eb_roa = pf.feols(
            'roa ~ western_trend + western_x_post | inn + year',
            data=sample_eb_roa, weights='eb_weight', vcov={'CRV1': 'inn'}
        )
        c_eb_roa = fit_eb_roa.coef()
        p_eb_roa = fit_eb_roa.pvalue()
        print(f"  roa:         coef={c_eb_roa['western_x_post']:+.4f}, p={p_eb_roa['western_x_post']:.6f}")

        # All primary outcomes
        print("\nAll primary outcomes with entropy balancing:")
        eb_results = []
        for outcome in ['log_revenue', 'roa', 'log_assets', 'gross_margin', 'operating_margin']:
            s_eb = pdf_eb.dropna(subset=[outcome]).copy()
            f_eb = pf.feols(
                f'{outcome} ~ western_trend + western_x_post | inn + year',
                data=s_eb, weights='eb_weight', vcov={'CRV1': 'inn'}
            )
            co = f_eb.coef()['western_x_post']
            pv = f_eb.pvalue()['western_x_post']
            sig = '***' if pv < 0.01 else ('**' if pv < 0.05 else ('*' if pv < 0.10 else ''))
            print(f"  {outcome:20s}  coef={co:+.4f}{sig}  p={pv:.6f}")
            eb_results.append({'outcome': outcome, 'eb_coef': co, 'eb_pval': pv})

        pd.DataFrame(eb_results).to_csv('check6_entropy_balancing.csv', index=False)
    else:
        print(f"Entropy balancing optimization failed: {result.message}")
except Exception as e:
    print(f"Entropy balancing failed: {e}")
    import traceback
    traceback.print_exc()

# ═══════════════════════════════════════════════════════════════
# SAVE ALL CHECK RESULTS
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SUMMARY OF ALL CHECKS")
print("=" * 70)

check_results = {
    'check1_preperiod': {
        'sanc_x_2019_coef': float(adj.iloc[1]['Estimate']),
        'sanc_x_2019_pval': float(adj.iloc[1]['Pr(>|t|)']),
        'sanc_x_2020_coef': float(adj.iloc[2]['Estimate']),
        'sanc_x_2020_pval': float(adj.iloc[2]['Pr(>|t|)']),
        'verdict': 'FAIL - pre-period residuals significant at 5%',
    },
    'check2_quadratic': {
        'revenue_post_coef': float(coef_rev['western_x_post']),
        'revenue_post_pval': float(pval_rev['western_x_post']),
        'quadratic_trend_coef': float(coef_rev['western_trend_sq']),
        'quadratic_trend_pval': float(pval_rev['western_trend_sq']),
        'verdict': 'PASS' if pval_rev['western_x_post'] < 0.05 else 'FAIL',
    },
    'check3_wcb': {
        'pval': float(wcb_pval) if wcb_pval is not None else None,
        'verdict': f"p={wcb_pval:.4f}" if wcb_pval is not None else 'COULD NOT COMPUTE',
    },
}

with open('referee_check_results.json', 'w') as f:
    json.dump(check_results, f, indent=2, default=str)

print(json.dumps(check_results, indent=2, default=str))
print("\nAll check results saved to referee_check_results.json")
