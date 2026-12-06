"""DAY 1 TESTS: Mechanism Identification and Final Robustness — single safe file."""
import gc, json, os, re, warnings
import numpy as np
import pandas as pd
import pyfixest as pf
warnings.filterwarnings('ignore')
os.chdir('/home/steppen0mad/Desktop/Paper.ru')

# ── Helper ────────────────────────────────────────────────────
def extract_year_safe(coef_name):
    try:
        s = str(coef_name)
        if '[T.' in s:
            return int(s.split('[T.')[1].split(']')[0].split(':')[0])
        if '::' in s:
            return int(s.split('::')[1].split(':')[0])
        yrs = re.findall(r'20[12]\d', s)
        if yrs:
            return int(yrs[0])
    except:
        pass
    return None

# ── SETUP ─────────────────────────────────────────────────────
pdf = pd.read_parquet('analysis_panel.parquet')
sanctions = pd.read_parquet('sanctioned_firms.parquet')
sanctions['inn'] = sanctions['inn'].astype(str)

with open('rfsd_metadata.json') as f:
    meta = json.load(f)

print(f"Panel: {len(pdf):,} obs, {pdf['inn'].nunique():,} firms")
print(f"Sanctions file: {len(sanctions):,} unique INNs")
print(f"Sanctions columns: {sanctions.columns.tolist()}")
print(f"\nSample sanctions rows:")
print(sanctions.head(10).to_string())
print(f"\nfirst_seen dtype: {sanctions['first_seen'].dtype}")
print(f"first_seen samples: {sanctions['first_seen'].head(20).tolist()}")
print(f"first_seen nulls: {sanctions['first_seen'].isna().sum()}")

# ══════════════════════════════════════════════════════════════
# TEST 1: DESIGNATION VINTAGE SPLIT
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 85)
print("TEST 1: DESIGNATION VINTAGE SPLIT (2014-era vs 2022-era)")
print("=" * 85)

# 1a — Validate against known firms
known = {
    '7736050003': ('Gazprom', '2022'),
    '7706107510': ('Rosneft', '2014'),
    '7710030411': ('Russian Railways', '2022'),
    '7706004101': ('Surgutneftegas', '2022'),
}
print("\n--- Validation against known dates ---")
for inn, (name, era) in known.items():
    m = sanctions[sanctions['inn'] == inn]
    if len(m):
        fs = m['first_seen'].iloc[0]
        ds = m['datasets'].iloc[0] if 'datasets' in m.columns else 'N/A'
        print(f"  {name} ({inn}): first_seen={fs}  expected={era}  datasets={ds}")
    else:
        print(f"  {name} ({inn}): NOT IN FILE")

# 1a — Parse first_seen year
def parse_fs_year(val):
    if pd.isna(val):
        return None
    yrs = re.findall(r'(20[012]\d)', str(val))
    return int(yrs[0]) if yrs else None

sanctions['fs_year'] = sanctions['first_seen'].apply(parse_fs_year)
print("\n--- first_seen year distribution ---")
print(sanctions['fs_year'].value_counts().sort_index().to_string())
print(f"Null/unparseable: {sanctions['fs_year'].isna().sum()}")

# 1b — Classify
n_with = sanctions['fs_year'].notna().sum()
n_pre = (sanctions['fs_year'] < 2022).sum()
n_post = (sanctions['fs_year'] >= 2022).sum()
print(f"\nParseable: {n_with}, Pre-2022: {n_pre}, 2022+: {n_post}")

use_fs = (n_with / len(sanctions) > 0.8) and n_pre > 100 and n_post > 100

if use_fs:
    print("Using first_seen year.")
    sanctions['vintage'] = np.where(sanctions['fs_year'] < 2022, 'pre2022', 'post2022')
    sanctions.loc[sanctions['fs_year'].isna(), 'vintage'] = 'unknown'
else:
    print("first_seen unreliable. Attempting dataset-based classification...")
    if 'datasets' in sanctions.columns:
        print("\nTop 20 dataset values:")
        print(sanctions['datasets'].value_counts().head(20).to_string())
    # Try to classify based on dataset names
    # Common pre-2022 lists: eu_fsf (EU Financial Sanctions), us_ofac_sdn, ua_ lists existed pre-2022
    # But most were created post-2022 for the Ukraine war
    # Try: if datasets contain any list known to have existed before 2022
    pre2022_indicators = ['2014', '2015', '2016', '2017', '2018', '2019', '2020', '2021']
    if 'datasets' in sanctions.columns:
        # Check if any dataset string contains pre-2022 year indicators
        # Actually, let's just check the first_seen field more carefully
        print("\nfirst_seen value_counts (raw):")
        print(sanctions['first_seen'].astype(str).str[:10].value_counts().head(30).to_string())
    sanctions['vintage'] = 'unknown'

print(f"\nVintage distribution:")
print(sanctions['vintage'].value_counts())

# 1c — Merge and run
vc = sanctions['vintage'].value_counts()
has_vintage = (vc.get('pre2022', 0) > 50 and vc.get('post2022', 0) > 50)

if has_vintage:
    vmap = sanctions[['inn', 'vintage']].drop_duplicates('inn')
    pdf = pdf.merge(vmap, on='inn', how='left')
    pdf['vintage'] = pdf['vintage'].fillna('control')
    pdf['is_pre2022'] = (pdf['vintage'] == 'pre2022').astype(float)
    pdf['is_post2022v'] = (pdf['vintage'] == 'post2022').astype(float)
    pdf['pre2022_x_post'] = pdf['is_pre2022'] * pdf['post2022']
    pdf['post2022v_x_post'] = pdf['is_post2022v'] * pdf['post2022']
    pdf['pre2022_trend'] = pdf['is_pre2022'] * pdf['year_centered']
    pdf['post2022v_trend'] = pdf['is_post2022v'] * pdf['year_centered']

    n_pre_t = pdf[pdf['is_pre2022'] == 1]['inn'].nunique()
    n_post_t = pdf[pdf['is_post2022v'] == 1]['inn'].nunique()
    print(f"\nPre-2022 vintage in panel: {n_pre_t}")
    print(f"Post-2022 vintage in panel: {n_post_t}")

    outcomes = ['log_revenue', 'roa', 'log_assets', 'gross_margin', 'operating_margin']
    vrows = []
    print(f"\n{'Outcome':<22} {'Vintage':<22} {'Coef':>10} {'SE':>10} {'p':>10} {'N_tr':>6}")
    print("-" * 85)
    for oc in outcomes:
        for vname, is_col in [('Pre-2022', 'is_pre2022'), ('Post-2022', 'is_post2022v')]:
            samp = pdf[(pdf['vintage'].isin([vname.lower().replace('-',''), 'control']))
                       if False else  # placeholder
                       (pdf[is_col] == 1) | (pdf['vintage'] == 'control')].copy()
            samp['tx_post'] = samp[is_col] * samp['post2022']
            samp['tx_trend'] = samp[is_col] * samp['year_centered']
            samp = samp.dropna(subset=[oc])
            try:
                fit = pf.feols(f"{oc} ~ tx_trend + tx_post | inn + year",
                               data=samp, weights="cem_weight", vcov={"CRV1": "inn"})
                c, se, p = fit.coef()['tx_post'], fit.se()['tx_post'], fit.pvalue()['tx_post']
                nt = samp[samp[is_col] == 1]['inn'].nunique()
            except Exception as e:
                c, se, p, nt = np.nan, np.nan, np.nan, 0
                print(f"  ERROR {oc} {vname}: {e}")
            sig = '***' if p < .01 else '**' if p < .05 else '*' if p < .10 else ''
            print(f"{oc:<22} {vname:<22} {c:>+10.4f} {se:>10.4f} {p:>10.4f}{sig:<3} {nt:>6}")
            vrows.append(dict(outcome=oc, vintage=vname, coef=c, se=se, pval=p, n_treated=nt))

    pd.DataFrame(vrows).to_csv('test1_vintage_split.csv', index=False)

    # Joint specification
    print("\n--- Joint specification (both vintages, common controls) ---")
    for oc in ['log_revenue', 'roa']:
        samp = pdf.dropna(subset=[oc])
        try:
            fj = pf.feols(
                f"{oc} ~ pre2022_trend + post2022v_trend + pre2022_x_post + post2022v_x_post | inn + year",
                data=samp, weights="cem_weight", vcov={"CRV1": "inn"})
            cp = fj.coef()['pre2022_x_post']
            cq = fj.coef()['post2022v_x_post']
            pp = fj.pvalue()['pre2022_x_post']
            pq = fj.pvalue()['post2022v_x_post']
            sp = '***' if pp < .01 else '**' if pp < .05 else '*' if pp < .10 else ''
            sq = '***' if pq < .01 else '**' if pq < .05 else '*' if pq < .10 else ''
            print(f"  {oc}: pre2022={cp:+.4f}{sp} post2022={cq:+.4f}{sq}  diff={cq-cp:+.4f}")
        except Exception as e:
            print(f"  {oc} joint failed: {e}")

    print("\nINTERPRETATION:")
    print("  Both similar → Western exit (market-wide)")
    print("  Only post-2022 → state response to NEW designation")
    print("  Pre-2022 > post-2022 → cumulative adaptation")
else:
    print("\nSKIPPING TEST 1 regressions: insufficient vintage classification.")
    print("Manual review needed based on datasets values printed above.")

gc.collect()

# ══════════════════════════════════════════════════════════════
# TEST 2: SECTOR-LEVEL CLUSTERING
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 85)
print("TEST 2: INFERENCE UNDER SECTOR-LEVEL CLUSTERING")
print("=" * 85)

n_okved2 = pdf['okved_2digit'].nunique()
print(f"OKVED 2-digit clusters: {n_okved2}")

outcomes = ['log_revenue', 'roa', 'log_assets', 'gross_margin', 'operating_margin']
print(f"\n{'Outcome':<22} {'Firm-CL coef':>12} {'Firm-CL p':>10} {'Sect-CL p':>12} {'Result':>10}")
print("-" * 70)

scl_rows = []
for oc in outcomes:
    s = pdf.dropna(subset=[oc])
    ff = pf.feols(f"{oc} ~ western_trend + western_x_post | inn + year",
                  data=s, weights="cem_weight", vcov={"CRV1": "inn"})
    cf = ff.coef()['western_x_post']
    pf_val = ff.pvalue()['western_x_post']

    # Sector clustering — try okved_2digit first, fall back to okved_section
    ps = np.nan
    cl_level = 'okved_2digit'
    try:
        fs = pf.feols(f"{oc} ~ western_trend + western_x_post | inn + year",
                      data=s, weights="cem_weight", vcov={"CRV1": "okved_2digit"})
        ps = fs.pvalue()['western_x_post']
    except:
        cl_level = 'okved_section'
        try:
            fs = pf.feols(f"{oc} ~ western_trend + western_x_post | inn + year",
                          data=s, weights="cem_weight", vcov={"CRV1": "okved_section"})
            ps = fs.pvalue()['western_x_post']
        except:
            pass

    tag = "STILL SIG" if ps < .05 else "MARGINAL" if ps < .10 else "LOST SIG"
    print(f"{oc:<22} {cf:>+12.4f} {pf_val:>10.4f} {ps:>12.4f}    {tag:>10}")
    scl_rows.append(dict(outcome=oc, coef=cf, pval_firm=pf_val, pval_sector=ps, cl_level=cl_level))

pd.DataFrame(scl_rows).to_csv('test2_sector_clustering.csv', index=False)

# ══════════════════════════════════════════════════════════════
# TEST 3: ASSET DECOMPOSITION
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 85)
print("TEST 3: WHAT DROVE THE +57% ASSET GROWTH?")
print("=" * 85)

pdf['working_capital_share'] = np.where(
    pdf['line_1600'] > 0,
    (pdf['line_1200'] - pdf['line_1250']) / pdf['line_1600'], np.nan)

pdf['financial_asset_share'] = np.where(
    (pdf['line_1600'] > 0) & pdf['line_1100'].notna() & pdf['line_1150'].notna(),
    (pdf['line_1100'] - pdf['line_1150']) / pdf['line_1600'], np.nan)

pdf['log_fixed_assets'] = np.where(pdf['line_1150'] > 0, np.log(pdf['line_1150']), np.nan)

pdf['cash_share'] = np.where(pdf['line_1600'] > 0, pdf['line_1250'] / pdf['line_1600'], np.nan)

# Winsorize at 1/99 per year — vectorised (no slow lambda)
for var in ['working_capital_share', 'financial_asset_share', 'cash_share']:
    q01 = pdf.groupby('year')[var].transform('quantile', 0.01)
    q99 = pdf.groupby('year')[var].transform('quantile', 0.99)
    pdf[var] = pdf[var].clip(lower=q01, upper=q99)

asset_oc = {
    'log_assets':             'Total Assets (log)',
    'log_fixed_assets':       'Fixed Assets (log)',
    'working_capital_share':  'Working Capital / Assets',
    'financial_asset_share':  'Financial Assets / Assets',
    'cash_share':             'Cash / Assets',
    'log_cash':               'Cash (log)',
}

print(f"\n{'Label':<30} {'DiD coef':>10} {'SE':>10} {'p':>10} {'Trend':>10}")
print("-" * 75)
arows = []
for oc, lab in asset_oc.items():
    s = pdf.dropna(subset=[oc])
    try:
        fit = pf.feols(f"{oc} ~ western_trend + western_x_post | inn + year",
                       data=s, weights="cem_weight", vcov={"CRV1": "inn"})
        c = fit.coef()['western_x_post']
        se = fit.se()['western_x_post']
        p = fit.pvalue()['western_x_post']
        tr = fit.coef()['western_trend']
        sig = '***' if p < .01 else '**' if p < .05 else '*' if p < .10 else ''
        print(f"{lab:<30} {c:>+10.4f} {se:>10.4f} {p:>10.4f}{sig:<3} {tr:>+10.4f}")
        arows.append(dict(outcome=oc, label=lab, coef=c, se=se, pval=p, trend=tr))
    except Exception as e:
        print(f"{lab:<30} ERROR: {e}")

pd.DataFrame(arows).to_csv('test3_asset_decomposition.csv', index=False)
gc.collect()

# ══════════════════════════════════════════════════════════════
# TEST 4: SECTOR AGGREGATE CHECK
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 85)
print("TEST 4: DID ENTIRE SECTORS GROW, OR ONLY DESIGNATED FIRMS?")
print("=" * 85)

rev_pos = pdf[pdf['line_2110'] > 0].copy()

# Compute total and sanctioned revenue per sector×year separately
total = rev_pos.groupby(['okved_section', 'year']).agg(
    total_revenue=('line_2110', 'sum'),
    n_firms=('inn', 'nunique'),
).reset_index()

sanc_rev = (rev_pos[rev_pos['sanctioned_western'] == 1]
            .groupby(['okved_section', 'year'])['line_2110'].sum()
            .reset_index(name='sanc_revenue'))

sector_agg = total.merge(sanc_rev, on=['okved_section', 'year'], how='left')
sector_agg['sanc_revenue'] = sector_agg['sanc_revenue'].fillna(0)
sector_agg['log_total_revenue'] = np.log(sector_agg['total_revenue'])
sector_agg['sanc_share'] = sector_agg['sanc_revenue'] / sector_agg['total_revenue']

# Exposure = 2021 sanctioned share
exp21 = (sector_agg[sector_agg['year'] == 2021][['okved_section', 'sanc_share']]
         .rename(columns={'sanc_share': 'exposure_2021'}))

print("Sanctioned share of 2021 sector revenue:")
for _, r in exp21.sort_values('exposure_2021', ascending=False).iterrows():
    print(f"  {r['okved_section']}: {r['exposure_2021']:.4f}")

sector_agg = sector_agg.merge(exp21, on='okved_section', how='left')

# Simple pre-post growth × exposure correlation
from scipy import stats
pre = sector_agg[sector_agg['year'] < 2022].groupby('okved_section')['log_total_revenue'].mean()
post = sector_agg[sector_agg['year'] >= 2022].groupby('okved_section')['log_total_revenue'].mean()
diff = post - pre
exp = exp21.set_index('okved_section')['exposure_2021']
common = diff.index.intersection(exp.index)

corr, corr_p = stats.pearsonr(exp[common], diff[common])
print(f"\nCorrelation (sector exposure × post-2022 growth): r={corr:.3f}, p={corr_p:.3f}, N={len(common)}")
if corr > 0:
    print("  POSITIVE → high-exposure sectors grew more → sector-wide benefit")
else:
    print("  NEGATIVE → designated firms captured at expense of sector")

import statsmodels.api as sm
X = sm.add_constant(exp[common].astype(float))
y = diff[common].astype(float)
ols = sm.OLS(y, X).fit()
print(f"  OLS: exposure coef = {ols.params.iloc[1]:.4f}, p = {ols.pvalues.iloc[1]:.3f}")

sector_agg.to_csv('test4_sector_aggregates.csv', index=False)
del rev_pos, total, sanc_rev, sector_agg; gc.collect()

# ══════════════════════════════════════════════════════════════
# TEST 5: REVENUE PLATEAU BY SECTOR
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 85)
print("TEST 5: DID THE 2024 PLATEAU OCCUR IN ALL SECTORS?")
print("=" * 85)

# Use manual dummies (i() causes singularity with small samples)
raw_years = [2018, 2019, 2020, 2022, 2023, 2024]
for y in raw_years:
    col = f'sx_{y}'
    if col not in pdf.columns:
        pdf[col] = ((pdf['year'] == y) * pdf['sanctioned_western']).astype(float)

dummy_str = ' + '.join(f'sx_{y}' for y in raw_years)

for sector in ['C', 'G', 'J', 'M']:
    samp = pdf[pdf['okved_section'] == sector].dropna(subset=['log_revenue']).copy()
    nt = samp[samp['sanctioned_western'] == 1]['inn'].nunique()
    if nt < 20:
        print(f"\nSection {sector}: only {nt} treated, skipping")
        continue
    try:
        fit = pf.feols(f"log_revenue ~ {dummy_str} | inn + year",
                       data=samp, weights="cem_weight", vcov={"CRV1": "inn"})
        ct = fit.tidy()
        print(f"\nSection {sector} (N_treated={nt}):")
        for y in [2022, 2023, 2024]:
            row = ct[ct['Coefficient'] == f'sx_{y}']
            if len(row):
                e, p = row.iloc[0]['Estimate'], row.iloc[0]['Pr(>|t|)']
                sig = '***' if p < .01 else '**' if p < .05 else '*' if p < .10 else ''
                print(f"  {y}: {e:+.3f} (p={p:.3f}){sig}")
        ct.to_csv(f'test5_event_study_section_{sector}.csv', index=False)
    except Exception as e:
        print(f"\nSection {sector}: ERROR — {e}")

gc.collect()

# ══════════════════════════════════════════════════════════════
# TEST 6: NEW FIRM ENTRY
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 85)
print("TEST 6: EXTENSIVE MARGIN — NEW FIRM ENTRY BY SECTOR")
print("=" * 85)

first_yr = (pdf[pdf['line_2110'] > 0]
            .groupby('inn')['year'].min()
            .reset_index(name='first_year'))

first_sec = first_yr.merge(
    pdf[['inn', 'okved_section']].drop_duplicates('inn'), on='inn', how='left')

entry = (first_sec.groupby(['okved_section', 'first_year']).size()
         .reset_index(name='n_new').rename(columns={'first_year': 'year'}))

pivot = entry.pivot(index='year', columns='okved_section', values='n_new').fillna(0).astype(int)
key_sectors = [s for s in ['B', 'C', 'G', 'H', 'J', 'M'] if s in pivot.columns]
print("\nNew firm entries by sector × year:")
print(pivot[key_sectors].to_string())

for sec in ['C', 'G', 'J', 'M', 'B']:
    sd = entry[entry['okved_section'] == sec]
    pre = sd[sd['year'] < 2022]['n_new'].mean()
    post = sd[sd['year'] >= 2022]['n_new'].mean()
    ch = ((post / pre) - 1) * 100 if pre > 0 else np.nan
    print(f"\n  Section {sec}: pre avg={pre:.0f}, post avg={post:.0f}, change={ch:+.1f}%")

entry.to_csv('test6_new_entry.csv', index=False)

# ══════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════
print("\n" + "=" * 85)
print("SAVING")
print("=" * 85)

# Save updated panel with new asset decomposition columns
new_cols = ['working_capital_share', 'financial_asset_share', 'log_fixed_assets', 'cash_share']
existing_cols = [c for c in new_cols if c in pdf.columns]
if existing_cols:
    pdf.to_parquet('analysis_panel.parquet', index=False)
    print(f"Panel updated with: {existing_cols}")

for f in sorted(os.listdir('.')):
    if f.startswith('test') and (f.endswith('.csv') or f.endswith('.json')):
        print(f"  {f} ({os.path.getsize(f)/1024:.1f} KB)")

print("\n=== WHICH TESTS MATTER ===")
print("TEST 1 (Vintage): mechanism interpretation")
print("TEST 2 (Sector CL): if revenue loses sig → fundamental problem")
print("TEST 3 (Asset decomp): explains the +57%")
print("TEST 4 (Sector agg): market-wide vs designated-only")
print("TEST 5 (Plateau): dynamics narrative")
print("TEST 6 (Entry): open market vs state channeling")
