"""Phase 5: Figures and Tables — Sanctioned but Growing"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import json
import os

os.chdir('/home/steppen0mad/Desktop/Paper.ru')

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'legend.fontsize': 10,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.spines.top': False,
    'axes.spines.right': False,
})

with open('phase4_results.json', 'r') as f:
    p4 = json.load(f)

# ═══════════════════════════════════════════════════════════════
# Figure 1: Revenue Event Study
# ═══════════════════════════════════════════════════════════════
print("=== Figure 1: Revenue Event Study ===")

raw = pd.read_csv('raw_event_study_revenue.csv')
adj = pd.read_csv('trend_adjusted_event_study_revenue.csv')

# Raw: 6 rows = years [2018, 2019, 2020, 2022, 2023, 2024] (2021 = reference)
raw_years = [2018, 2019, 2020, 2022, 2023, 2024]
raw['year'] = raw_years

# Trend-adjusted: 6 rows = [western_trend, sanc_x_2019, sanc_x_2020, sanc_x_2022, sanc_x_2023, sanc_x_2024]
# Skip row 0 (trend coefficient), rows 1-5 are year dummies
adj_event = adj.iloc[1:].copy().reset_index(drop=True)
adj_event['year'] = [2019, 2020, 2022, 2023, 2024]

fig, ax = plt.subplots(figsize=(8, 5))

ax.errorbar(raw['year'] - 0.1, raw['Estimate'],
            yerr=1.96 * raw['Std. Error'],
            fmt='o', color='#aaaaaa', markersize=5, capsize=3,
            label='Raw event study', zorder=2)
ax.errorbar(adj_event['year'] + 0.1, adj_event['Estimate'],
            yerr=1.96 * adj_event['Std. Error'],
            fmt='D', color='#2c3e50', markersize=6, capsize=3,
            label='Trend-adjusted', zorder=3)

ax.axhline(y=0, color='black', linewidth=0.5)
ax.axvline(x=2021.5, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax.scatter([2021], [0], marker='x', color='black', s=50, zorder=4)
# Also show 2018 as zero for trend-adjusted (dropped as reference)
ax.scatter([2018 + 0.1], [0], marker='x', color='#2c3e50', s=30, zorder=4, alpha=0.5)
ax.set_ylabel('Coefficient (log points)')
ax.set_xlabel('Year')
ax.legend(frameon=False, loc='upper left')
ax.text(2021.7, ax.get_ylim()[1] * 0.9, 'Sanctions\nimposed', fontsize=9, ha='left', va='top', alpha=0.6)

plt.tight_layout()
plt.savefig('figure1_revenue_event_study.pdf')
plt.savefig('figure1_revenue_event_study.png')
plt.close()
print("Figure 1 saved.")

# ═══════════════════════════════════════════════════════════════
# Figure 2: Financial Anatomy (Signature Figure)
# ═══════════════════════════════════════════════════════════════
print("\n=== Figure 2: Financial Anatomy ===")

anatomy_panels = [
    ('gross_margin',         'Gross Margin\n(Input cost pressure)'),
    ('operating_margin',     'Operating Margin\n(Operational efficiency)'),
    ('financial_cost_ratio', 'Financial Costs / Assets\n(Borrowing costs)'),
    ('roa',                  'Net ROA\n(Bottom-line profitability)'),
    ('leverage',             'Leverage\n(Debt structure)'),
    ('liquidity_ratio',      'Cash / ST Liabilities\n(Liquidity position)'),
]

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()

for idx, (outcome, title) in enumerate(anatomy_panels):
    ax = axes[idx]
    try:
        df = pd.read_csv(f'event_study_{outcome}.csv')
        # 6 rows: [western_trend, sanc_x_2019, sanc_x_2020, sanc_x_2022, sanc_x_2023, sanc_x_2024]
        # Skip row 0 (trend), plot rows 1-5
        df_event = df.iloc[1:].copy().reset_index(drop=True)
        years = [2019, 2020, 2022, 2023, 2024]
        df_event['year'] = years

        ax.errorbar(df_event['year'], df_event['Estimate'],
                    yerr=1.96 * df_event['Std. Error'],
                    fmt='D', color='#2c3e50', markersize=5, capsize=3)
        ax.axhline(y=0, color='black', linewidth=0.5)
        ax.axvline(x=2021.5, color='black', linestyle='--', linewidth=0.8, alpha=0.4)
        # Reference points at 2018 and 2021
        ax.scatter([2018, 2021], [0, 0], marker='x', color='black', s=30, zorder=4)
        ax.set_title(title, fontsize=10)

        if idx >= 3:
            ax.set_xlabel('Year')
        if idx % 3 == 0:
            ax.set_ylabel('Coefficient')
    except Exception as e:
        ax.text(0.5, 0.5, f'No data:\n{e}', transform=ax.transAxes,
                ha='center', va='center', fontsize=9)

plt.suptitle('Financial Anatomy of Sanctions: Event Study Decomposition', fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig('figure2_anatomy.pdf')
plt.savefig('figure2_anatomy.png')
plt.close()
print("Figure 2 saved.")

# ═══════════════════════════════════════════════════════════════
# Figure 3: Filing Rate Divergence and Reporting Degradation
# ═══════════════════════════════════════════════════════════════
print("\n=== Figure 3: Opacity ===")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

# Panel A: Filing rates
filing = pd.read_csv('filing_rates.csv')
ax1.plot(filing['year'], filing['Control'], 'o-', color='#666666', label='Non-sanctioned', markersize=6)
ax1.plot(filing['year'], filing['Sanctioned'], 's-', color='#c0392b', label='Western-sanctioned', markersize=6)
ax1.axvline(x=2021.5, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
ax1.set_ylabel('Filing rate')
ax1.set_xlabel('Year')
ax1.set_ylim(0, 1.05)
ax1.legend(frameon=False)
ax1.set_title('A. Filing Rate Divergence')
ax1.text(2021.7, 0.97, 'Sanctions', fontsize=9, ha='left', alpha=0.5)

# Panel B: Degradation index
try:
    degrad = pd.read_csv('degradation_index.csv')
    ax2.plot(degrad['year'], degrad['Control'], 'o-', color='#666666', label='Non-sanctioned', markersize=6)
    ax2.plot(degrad['year'], degrad['Sanctioned'], 's-', color='#c0392b', label='Western-sanctioned', markersize=6)
    ax2.axvline(x=2021.5, color='black', linestyle='--', linewidth=0.8, alpha=0.5)
    ax2.set_ylabel('Degradation index (frac. BS lines unchanged YoY)')
    ax2.set_xlabel('Year')
    ax2.legend(frameon=False)
    ax2.set_title('B. Reporting Degradation')
except Exception as e:
    ax2.text(0.5, 0.5, f'No data: {e}', transform=ax2.transAxes, ha='center')

plt.tight_layout()
plt.savefig('figure3_opacity.pdf')
plt.savefig('figure3_opacity.png')
plt.close()
print("Figure 3 saved.")

# ═══════════════════════════════════════════════════════════════
# Figure 4: Permutation Histogram (Revenue)
# ═══════════════════════════════════════════════════════════════
print("\n=== Figure 4: Permutation (Revenue) ===")

placebo_revenue = np.load('placebo_revenue.npy')
real_coef_revenue = p4['real_coef_revenue']
perm_pval_revenue = p4['perm_pval_revenue']

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(placebo_revenue, bins=40, color='#cccccc', edgecolor='#999999', density=True)
ax.axvline(x=real_coef_revenue, color='#c0392b', linewidth=2,
           label=f'Actual estimate ({real_coef_revenue:.4f})')
ax.axvline(x=-real_coef_revenue, color='#c0392b', linewidth=1, linestyle=':', alpha=0.5)
ax.set_xlabel('Placebo coefficient (log revenue: western x post)')
ax.set_ylabel('Density')
ax.legend(frameon=False)
ax.text(0.95, 0.95, f'Permutation p = {perm_pval_revenue:.3f}',
        transform=ax.transAxes, ha='right', va='top', fontsize=10)

plt.tight_layout()
plt.savefig('figure4_placebo_revenue.pdf')
plt.savefig('figure4_placebo_revenue.png')
plt.close()
print("Figure 4 saved.")

# ═══════════════════════════════════════════════════════════════
# Figure 5: Rambachan-Roth Sensitivity
# ═══════════════════════════════════════════════════════════════
print("\n=== Figure 5: Rambachan-Roth ===")

rr = pd.read_csv('rambachan_roth_sensitivity.csv')
breakdown = p4['rr_breakdown']

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.fill_between(rr['Mbar'], rr['lb'], rr['ub'], alpha=0.2, color='#2c3e50')
ax.plot(rr['Mbar'], rr['lb'], '-', color='#2c3e50', linewidth=1)
ax.plot(rr['Mbar'], rr['ub'], '-', color='#2c3e50', linewidth=1)
ax.axhline(y=0, color='black', linewidth=0.5)

if isinstance(breakdown, (int, float)) and breakdown < 5.0:
    ax.axvline(x=breakdown, color='#c0392b', linestyle='--', linewidth=1)
    ax.text(breakdown + 0.1, ax.get_ylim()[1] * 0.8, f'Breakdown\nM = {breakdown}',
            color='#c0392b', fontsize=9)

ax.set_xlabel('M (relative magnitudes bound)')
ax.set_ylabel('95% Robust CI (first post-treatment, revenue)')
ax.set_title('Sensitivity to violations of parallel trends')
plt.tight_layout()
plt.savefig('figure5_rambachan_roth.pdf')
plt.savefig('figure5_rambachan_roth.png')
plt.close()
print("Figure 5 saved.")

# ═══════════════════════════════════════════════════════════════
# Figure 6: Robustness Coefficient Plot (all 5 primary outcomes)
# ═══════════════════════════════════════════════════════════════
print("\n=== Figure 6: Robustness ===")

rob_all = pd.read_csv('robustness_omnibus_all.csv')

# Create a multi-panel robustness figure: one panel per outcome
outcomes_for_rob = [
    ('log_revenue', 'Log Revenue'),
    ('roa', 'ROA'),
    ('log_assets', 'Log Assets'),
    ('gross_margin', 'Gross Margin'),
    ('operating_margin', 'Operating Margin'),
]

fig, axes = plt.subplots(1, 5, figsize=(18, 4), sharey=True)

for i, (outcome, label) in enumerate(outcomes_for_rob):
    ax = axes[i]
    coef_col = f'{outcome}_coef'
    pval_col = f'{outcome}_pval'

    coefs = rob_all[coef_col].values
    # Approximate SEs from p-values: se = |coef| / z where z = norm.ppf(1 - p/2)
    # But we only have coef and pval for most outcomes. Use rob_all data.
    # For a cleaner approach, compute CI from coef and pval:
    from scipy.stats import norm
    z_vals = norm.ppf(1 - rob_all[pval_col].values / 2)
    z_vals = np.where(z_vals == 0, 1e-10, z_vals)  # avoid division by zero
    ses = np.abs(coefs) / z_vals
    ses = np.where(np.isinf(ses) | np.isnan(ses), 0, ses)

    y_positions = range(len(rob_all))
    colors = ['#c0392b' if p < 0.05 else '#aaaaaa' for p in rob_all[pval_col]]

    for j in range(len(rob_all)):
        ax.errorbar(coefs[j], j, xerr=1.96 * ses[j],
                    fmt='D', color=colors[j], markersize=6, capsize=3, linewidth=1.2)

    ax.axvline(x=0, color='black', linewidth=0.5)
    ax.set_yticks(list(y_positions))
    if i == 0:
        ax.set_yticklabels(rob_all['spec'])
    else:
        ax.set_yticklabels([])
    ax.set_xlabel('DiD coefficient')
    ax.set_title(label, fontsize=11)
    ax.invert_yaxis()

plt.suptitle('Robustness Across Specifications', fontsize=13)
plt.tight_layout()
plt.savefig('figure6_robustness.pdf')
plt.savefig('figure6_robustness.png')
plt.close()
print("Figure 6 saved.")

# Also save the ROA-only version per instructions
rob_roa = pd.read_csv('robustness_omnibus_roa.csv')
fig, ax = plt.subplots(figsize=(7, 4))
y_positions = range(len(rob_roa))
ax.errorbar(rob_roa['coef'], list(y_positions),
            xerr=1.96 * rob_roa['se'],
            fmt='D', color='#2c3e50', markersize=7, capsize=4,
            linewidth=1.5)
ax.axvline(x=0, color='black', linewidth=0.5)
ax.set_yticks(list(y_positions))
ax.set_yticklabels(rob_roa['spec'])
ax.set_xlabel('DiD coefficient (ROA)')
ax.invert_yaxis()
plt.tight_layout()
plt.savefig('figure6_robustness_roa.pdf')
plt.savefig('figure6_robustness_roa.png')
plt.close()
print("Figure 6 (ROA version) saved.")

# ═══════════════════════════════════════════════════════════════
# Table 1: Summary Statistics (2021)
# ═══════════════════════════════════════════════════════════════
print("\n=== Table 1: Summary Statistics ===")

pdf = pd.read_parquet('analysis_panel.parquet')
bal = pdf[pdf['year'] == 2021].copy()

outcomes = {
    'log_revenue': 'Log Revenue',
    'log_assets': 'Log Total Assets',
    'roa': 'Net ROA',
    'gross_margin': 'Gross Margin',
    'operating_margin': 'Operating Margin',
    'financial_cost_ratio': 'Financial Costs / Assets',
    'leverage': 'Leverage',
    'equity_ratio': 'Equity / Assets',
    'liquidity_ratio': 'Cash / ST Liabilities',
    'fixed_asset_intensity': 'Fixed Assets / Total Assets',
}

rows = []
for var, label in outcomes.items():
    if var not in bal.columns:
        print(f"  WARNING: {var} not in panel")
        continue
    t = bal.loc[bal['sanctioned_western'] == 1, var].dropna()
    c = bal.loc[bal['sanctioned_western'] == 0, var].dropna()
    rows.append({
        'Variable': label,
        'Treated Mean': f"{t.mean():.3f}",
        'Treated SD': f"{t.std():.3f}",
        'Treated N': len(t),
        'Control Mean': f"{c.mean():.3f}",
        'Control SD': f"{c.std():.3f}",
        'Control N': len(c),
    })

table1 = pd.DataFrame(rows)
print(table1.to_string(index=False))
table1.to_csv('table1_summary_stats.csv', index=False)
print("Table 1 saved.")

# ═══════════════════════════════════════════════════════════════
# Raw means table (for referee intuition)
# ═══════════════════════════════════════════════════════════════
print("\n=== Raw Means by Year x Treatment ===")

agg_cols = {}
for c in ['line_2110', 'line_1600', 'line_2400', 'roa', 'leverage']:
    if c in pdf.columns:
        agg_cols[c] = 'mean'
if 'filed' in pdf.columns:
    agg_cols['filed'] = 'mean'

if agg_cols:
    raw_means = pdf.groupby(['year', 'sanctioned_western']).agg(agg_cols).round(2)
    raw_means.to_csv('raw_means_by_year_treatment.csv')
    print("Raw means table saved.")
else:
    print("No raw line columns available for means table.")

# ═══════════════════════════════════════════════════════════════
# Table 2: Main anatomy LaTeX (already exists as table2_anatomy.csv)
# ═══════════════════════════════════════════════════════════════
print("\n=== Table 2: Main Results (LaTeX) ===")

if os.path.exists('table2_anatomy.csv'):
    t2 = pd.read_csv('table2_anatomy.csv')
    print(t2.to_string(index=False))

    # Also create LaTeX version
    def stars(p):
        if p < 0.01: return '***'
        if p < 0.05: return '**'
        if p < 0.10: return '*'
        return ''

    latex_lines = []
    latex_lines.append(r'\begin{table}[htbp]')
    latex_lines.append(r'\centering')
    latex_lines.append(r'\caption{Financial Anatomy of Sanctions: DiD Estimates}')
    latex_lines.append(r'\label{tab:anatomy}')
    latex_lines.append(r'\begin{tabular}{lcccc}')
    latex_lines.append(r'\hline\hline')
    latex_lines.append(r'Outcome & Coefficient & Std. Error & p-value & N \\')
    latex_lines.append(r'\hline')

    for _, row in t2.iterrows():
        outcome = row.iloc[0]
        coef = row['did_coef']
        se = row['did_se']
        pval = row['did_pval']
        n = row['nobs'] if 'nobs' in t2.columns else ''
        s = stars(pval)
        latex_lines.append(f'{outcome} & {coef:.4f}{s} & ({se:.4f}) & {pval:.3f} & {int(n) if n else ""} \\\\')

    latex_lines.append(r'\hline\hline')
    latex_lines.append(r'\end{tabular}')
    latex_lines.append(r'\end{table}')

    latex_str = '\n'.join(latex_lines)
    with open('table2_anatomy.tex', 'w') as f:
        f.write(latex_str)
    print("LaTeX table saved to table2_anatomy.tex")
else:
    print("table2_anatomy.csv not found.")

# ═══════════════════════════════════════════════════════════════
# Table 3: Sector Heterogeneity
# ═══════════════════════════════════════════════════════════════
print("\n=== Table 3: Sector Heterogeneity ===")

if os.path.exists('sector_heterogeneity.csv'):
    sh = pd.read_csv('sector_heterogeneity.csv')
    print(sh.to_string(index=False))
else:
    print("sector_heterogeneity.csv not found.")

# ═══════════════════════════════════════════════════════════════
# Phase 6: Compile all outputs
# ═══════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("PHASE 6: COMPILING ALL OUTPUTS")
print("=" * 60)

import shutil

os.makedirs('paper_outputs', exist_ok=True)

# Copy all figures
figure_files = [
    'figure1_revenue_event_study',
    'figure2_anatomy',
    'figure3_opacity',
    'figure4_placebo_revenue',
    'figure5_rambachan_roth',
    'figure6_robustness',
    'figure6_robustness_roa',
]

for f in figure_files:
    for ext in ['.pdf', '.png']:
        path = f'{f}{ext}'
        if os.path.exists(path):
            shutil.copy(path, f'paper_outputs/{path}')

# Copy all tables and data
table_files = [
    'table1_summary_stats.csv',
    'table2_anatomy.csv',
    'table2_anatomy.tex',
    'table2_main_results.tex',
    'robustness_omnibus_all.csv',
    'robustness_omnibus_roa.csv',
    'raw_means_by_year_treatment.csv',
    'filing_rates.csv',
    'degradation_index.csv',
    'sectoral_exposure.csv',
    'spillover_descriptive.csv',
    'nonfiling_profile.csv',
    'size_heterogeneity_roa.csv',
    'rambachan_roth_sensitivity.csv',
    'sector_heterogeneity.csv',
    'balance_table.csv',
    'check_a_size_trajectories.csv',
    'check_b_lee_bounds.csv',
    'phase3_results.json',
    'phase4_results.json',
    'rfsd_metadata.json',
]

for f in table_files:
    if os.path.exists(f):
        shutil.copy(f, f'paper_outputs/{f}')

# Copy all event study CSVs
for f in os.listdir('.'):
    if f.startswith('event_study_') and f.endswith('.csv'):
        shutil.copy(f, f'paper_outputs/{f}')
    if f.startswith('raw_event_study_') and f.endswith('.csv'):
        shutil.copy(f, f'paper_outputs/{f}')
    if f.startswith('trend_adjusted_') and f.endswith('.csv'):
        shutil.copy(f, f'paper_outputs/{f}')

# Key numbers for text
with open('phase3_results.json', 'r') as f:
    p3 = json.load(f)
with open('rfsd_metadata.json', 'r') as f:
    meta = json.load(f)

key_numbers = {
    'n_treated': int(pdf[pdf['sanctioned_western'] == 1]['inn'].nunique()),
    'n_control': int(pdf[pdf['sanctioned_western'] == 0]['inn'].nunique()),
    'n_total_obs': len(pdf),
    'years': meta['available_years'],
    'n_post_years': meta['n_post'],
    'anatomy': p3.get('anatomy_pooled', {}),
    'perm_pval_revenue': p4.get('perm_pval_revenue'),
    'perm_pval_roa': p4.get('perm_pval_roa'),
    'wcb_pval': p4.get('wcb_pval'),
    'rr_breakdown': p4.get('rr_breakdown'),
}

with open('paper_outputs/key_numbers.json', 'w') as f:
    json.dump(key_numbers, f, indent=2, default=str)

# Print manifest
print("\nFigures:")
for f in sorted(os.listdir('paper_outputs')):
    if f.endswith('.pdf'):
        size = os.path.getsize(f'paper_outputs/{f}')
        print(f"  {f} ({size/1024:.1f} KB)")

print("\nTables/Data:")
for f in sorted(os.listdir('paper_outputs')):
    if f.endswith('.csv') or f.endswith('.tex') or f.endswith('.json'):
        size = os.path.getsize(f'paper_outputs/{f}')
        print(f"  {f} ({size/1024:.1f} KB)")

print("\n" + "=" * 60)
print("ALL PHASES COMPLETE")
print("=" * 60)
