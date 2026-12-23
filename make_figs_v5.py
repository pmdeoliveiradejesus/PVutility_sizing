"""Figures of U-1 v5 from results/results_v5.json and results/map_*.npz. Run after run_v5.py."""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import u1core as c, u1map as m
from u1map import P, PG
R = json.load(open(c.path('results', 'results_v5.json'))); FD = c.path('figures'); os.makedirs(FD, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150, 'legend.fontsize': 8.5})
NAME = {'monteria': 'Montería (Colombia)', 'madrid': 'Madrid (Spain)'}; SHORT = {'monteria': 'Montería', 'madrid': 'Madrid'}
COL = {50: '#7a9cc6', 85: '#1f4e8c', 175: '#c0504d'}; SC = {'monteria': '#1f4e8c', 'madrid': '#c0504d'}
I = 0.077; ilr = P/100
def save(f, name, tight=True):
    if tight: f.tight_layout()
    f.savefig(os.path.join(FD, name+'.pdf'), bbox_inches='tight'); f.savefig(os.path.join(FD, name+'.png'), dpi=200, bbox_inches='tight')
    f.savefig(os.path.join(c.path('paper'), name+'.pdf'), bbox_inches='tight'); plt.close(f)   # the copy that the manuscript includes

# Fig 1: normalized NPV vs ILR with CAPEX-based bands, and clipping
f, ax = plt.subplots(1, 3, figsize=(11, 3.3))
for k, s in enumerate(('monteria', 'madrid')):
    for lam in (50, 85, 175):
        y = np.array(R[s]['curves'][str(lam)]); ax[k].plot(ilr, y, color=COL[lam], lw=1.7, label=f'{lam} US$/MWh')
        cl = R[s]['cells'][f'{lam}|{I}']; ax[k].axvspan(*cl['band'], color=COL[lam], alpha=0.13, lw=0); ax[k].plot(cl['ILR'], 1, 'o', ms=4, color=COL[lam])
    ax[k].axvline(R[s]['lcoe_min']['ILR'], ls=':', color='0.35', lw=1); ax[k].text(R[s]['lcoe_min']['ILR']+0.04, 0.05, 'min LCOE', fontsize=8, color='0.3')
    ax[k].set_ylim(0, 1.03); ax[k].set_xlim(1, 4.5); ax[k].set_xlabel('ILR (DC capacity / POI)'); ax[k].set_ylabel('NPV / max NPV'); ax[k].set_title(NAME[s], fontsize=10)
ax[0].legend(frameon=False, loc='lower right')
for s, ls in (('monteria', '-'), ('madrid', '--')):
    u = c.monteria_pv() if s == 'monteria' else c.madrid_pv(); ny = len(u)//8760; W = m.energy_curve(u, ny)
    ax[2].plot(PG/100, 100*(1-W/(u.sum()/ny*PG)), ls, color='k', lw=1.5, label=SHORT[s])
ax[2].set_xlim(1, 4.5); ax[2].set_ylim(0, 50); ax[2].set_xlabel('ILR'); ax[2].set_ylabel('Clipped energy (% of DC yield)'); ax[2].legend(frameon=False); ax[2].set_title('Clipping', fontsize=10)
save(f, 'fig_npv_bands')

# Fig 2: the marginal-yield rule. (a) weighted marginal yield w_rho with kinked thresholds; (b) collapse of the whole map
f, ax = plt.subplots(1, 2, figsize=(11, 3.9))
cdc0, cdc1 = R['c_dc'][str(I)], m.c_dc(I, above_inv=True)
for s in ('monteria', 'madrid'):
    mc = R[s]['marginal_yield_curve']; x = np.array(mc['ilr']); w = np.array(mc['w']); sel = (x >= 1.0) & (x <= 4.5)
    ax[0].plot(x[sel], w[sel], color=SC[s], lw=0.9, ls=':', alpha=0.8)
    wc = R[s]['weighted_yield_curve']; ax[0].plot(wc['ilr'], wc['w'], color=SC[s], lw=1.8, label=f"{SHORT[s]}: $w_\\rho$ (dotted: unweighted $w$)")
xx = np.linspace(1, 4.5, 400)
for lam, ls in ((50, ':'), (85, '--'), (175, '-.')):
    ws = 1e3*np.where(xx > 2.0, cdc1, cdc0)/lam; ax[0].plot(xx, ws, color='0.4', lw=0.9, ls=ls); ax[0].text(4.45, ws[-1]+18, f'w* at {lam} US$/MWh', ha='right', fontsize=8, color='0.3')
ax[0].set_xlim(1, 4.5); ax[0].set_ylim(0, 1700); ax[0].set_xlabel('ILR'); ax[0].set_ylabel('Marginal yield (kWh per kWdc per year)')
ax[0].legend(frameon=False, loc='upper right', bbox_to_anchor=(1, 0.8), fontsize=7.5); ax[0].set_title('(a) Weighted marginal yield and thresholds at 7.7%', fontsize=10)
lam_d = np.linspace(38, 210, 300)
for s, mk in (('monteria', 'o'), ('madrid', 's')):
    z = np.load(c.path('results', f'map_{s}.npz')); ok = ~np.isnan(z['ILR'])
    ax[1].scatter(z['WSTAR'][ok], z['ILR'][ok], s=6, marker=mk, color=SC[s], alpha=0.35, label=f'{SHORT[s]}: {ok.sum()} map points (price x rate)')
    W0 = np.array(R[s]['weighted_yield_curve']['w']); yy = [m.rule_from_curve(W0, l, I) for l in lam_d]
    ax[1].plot(1e3*cdc0/lam_d, yy, color=SC[s], lw=1.2)
ax[1].set_xscale('log'); ax[1].set_xlim(180, 1500); ax[1].set_xlabel('Threshold yield $w^* = c_{dc}/\\lambda$ (kWh per kWdc per year)'); ax[1].set_ylabel('NPV-optimal ILR*')
ax[1].legend(frameon=False, loc='upper right'); ax[1].set_title('(b) All prices and discount rates: one curve per site', fontsize=10)
save(f, 'fig_rule')

# Fig 3: duck curve, two framings, with the prediction from the marginal capture price
f, ax = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for k, s in enumerate(('monteria', 'madrid')):
    rows = pd.DataFrame(R[s]['duck']['rows'])
    for comp, st, lab in (('equal_average', 'o-', 'same mean price'), ('equal_capture', 's--', 'same ILR-1 capture price')):
        d = rows[rows.comp == comp].sort_values('cf')
        ax[k].plot(d.cf, d[f'ILR_{I}'], st, color='#1f4e8c', ms=4.5, lw=1.5, label=lab)
        ax[k].plot(d.cf, d['map_at_avg_capture'], st[0], mfc='none', color='0.55', ms=6, label='map at plant capture price' if comp == 'equal_average' else None)
    ax[k].axvline(R[s]['duck']['cf_hist'], color='0.5', ls=':', lw=1); ax[k].text(R[s]['duck']['cf_hist'], 1.52, ' historical', fontsize=8, color='0.4')
    ax[k].set_xlim(1.1, 0.55); ax[k].set_xticks([1.1, 1.0, 0.9, 0.8, 0.7, 0.6]); ax[k].set_xticklabels(['1.1', '1.0', '0.9', '0.8', '0.7', '0.6'])
    ax[k].set_xlabel('Capture factor of an ILR-1 plant'); ax[k].set_title(NAME[s], fontsize=10)
ax[0].set_ylabel('NPV-optimal ILR*'); ax[0].set_ylim(1.5, 2.8); ax[0].legend(frameon=False, loc='lower left')
save(f, 'fig_duck')

# Fig 4: history: plant capture factor and marginal capture price relative to the mean price
f, ax = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
for k, s in enumerate(('monteria', 'madrid')):
    d = pd.DataFrame(R[s]['history']['by_year'])
    ax[k].plot(d.year, d.capture_factor, 'o-', color='0.45', ms=3.5, lw=1.2, label='plant (average) capture price / mean price')
    ax[k].plot(d.year, d.marg_rel_mean, 's-', color=SC[s], ms=3.5, lw=1.5, label='marginal capture price / mean price')
    ax[k].axhline(1, color='0.75', lw=0.8); ax[k].set_title(NAME[s], fontsize=10); ax[k].set_xlabel('Year of spot prices')
    ax[k].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
ax[0].set_ylabel('Ratio to the mean spot price')
for a_ in ax: a_.legend(frameon=False, loc='lower left', fontsize=8)
save(f, 'fig_history')

# Fig 5: robust choice: max regret for the three scenario sets
f, ax = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
LAB = {'level_only': 'price level only', 'level_x_shape_equal_average': 'level x shape, same mean price', 'level_x_shape_equal_capture': 'level x shape, same capture price'}
CL = {'level_only': '0.3', 'level_x_shape_equal_average': '#1f4e8c', 'level_x_shape_equal_capture': '#c0504d'}
for k, s in enumerate(('monteria', 'madrid')):
    for key, v in R[s]['robust'].items():
        ax[k].plot(ilr, v['curve_maxregret'], color=CL[key], lw=1.6, label=f"{LAB[key]} (minimax {v['minimax_ILR']:.2f})")
    ax[k].axvline(R[s]['robust']['level_only']['central_ILR'], color='0.5', ls=':', lw=1)
    ax[k].set_xlim(1.4, 3.4); ax[k].set_ylim(0, 80); ax[k].set_xlabel('ILR'); ax[k].set_title(NAME[s], fontsize=10); ax[k].legend(frameon=False, loc='upper center', fontsize=7.5)
ax[0].set_ylabel('Maximum regret (M US$ per 100 MW POI)')
save(f, 'fig_robust')

# Fig 6: year-by-year optimum vs map at plant capture price and at marginal capture price
f, ax = plt.subplots(1, 2, figsize=(10, 3.3), sharey=True)
for k, s in enumerate(('monteria', 'madrid')):
    d = pd.read_csv(c.path('results', f'{s}_history_by_year.csv'))
    ax[k].plot(d.year, d.ILR, 's', color=SC[s], ms=5, label="optimum with the year's hourly prices")
    ax[k].plot(d.year, d.map_capture, 'o-', color='0.6', ms=3, lw=1, label='map at the plant capture price')
    ax[k].plot(d.year, d.map_marginal, 'x', color='k', ms=5, label='map at the marginal capture price')
    ax[k].set_title(NAME[s], fontsize=10); ax[k].set_xlabel('Year of spot prices (repeated for 20 years)')
    ax[k].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
ax[0].set_ylabel('NPV-optimal ILR*'); ax[0].legend(frameon=False, loc='upper left', fontsize=8)
save(f, 'fig_history_ilr')
print('ok', sorted(x for x in os.listdir(FD) if x.endswith('.pdf')))
