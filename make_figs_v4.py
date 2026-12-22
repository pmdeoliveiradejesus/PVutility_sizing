"""Figures of U-1 v4 from results/results_v4.json and results/map_*.npz. Run after run_v4.py."""
import os, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import u1core as c, u1map as m
from u1map import P, PG
R = json.load(open(c.path('results', 'results_v4.json'))); FD = c.path('figures'); os.makedirs(FD, exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150})
NAME = {'monteria': 'Montería (Colombia)', 'madrid': 'Madrid (Spain)'}; COL = {50: '#7a9cc6', 85: '#1f4e8c', 175: '#c0504d'}
ilr = P/100
def save(f, name): f.tight_layout(); f.savefig(os.path.join(FD, name+'.pdf')); f.savefig(os.path.join(FD, name+'.png'), dpi=200); plt.close(f)

# Fig 1: normalized NPV vs ILR (flat), with 1 % bands, plus clipping loss
f, ax = plt.subplots(1, 3, figsize=(10, 3.1))
for k, s in enumerate(('monteria', 'madrid')):
    for lam in (50, 85, 175):
        y = np.array(R[s]['curves'][str(lam)]); ax[k].plot(ilr, y, color=COL[lam], lw=1.6, label=f'{lam} US$/MWh')
        cl = R[s]['cells'][f'{lam}|0.077']; ax[k].axvspan(*cl['band'], color=COL[lam], alpha=0.12, lw=0)
        ax[k].plot(cl['ILR'], 1, 'o', ms=4, color=COL[lam])
    ax[k].axvline(R[s]['lcoe_min']['ILR'], ls=':', color='0.4', lw=1); ax[k].text(R[s]['lcoe_min']['ILR']+0.03, 0.05, 'LCOE min', fontsize=7, color='0.3')
    ax[k].set_ylim(0, 1.03); ax[k].set_xlim(1, 4.5); ax[k].set_xlabel('ILR (MWdc / MWac at POI)'); ax[k].set_ylabel('NPV / max NPV'); ax[k].set_title(NAME[s], fontsize=9)
ax[0].legend(frameon=False, fontsize=7, loc='lower right')
for s, ls in (('monteria', '-'), ('madrid', '--')):
    u = c.monteria_pv() if s == 'monteria' else c.madrid_pv(); ny = len(u)//8760; W = m.energy_curve(u, ny)
    ax[2].plot(PG/100, 100*(1-W/(u.sum()/ny*PG)), ls, color='k', lw=1.4, label=NAME[s].split(' ')[0])
ax[2].set_xlim(1, 4.5); ax[2].set_ylim(0, 50); ax[2].set_xlabel('ILR'); ax[2].set_ylabel('Clipped energy (% of DC yield)'); ax[2].legend(frameon=False, fontsize=7); ax[2].set_title('Clipping', fontsize=9)
save(f, 'fig_npv_bands')

# Fig 2: decision map
f, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
for k, s in enumerate(('monteria', 'madrid')):
    z = np.load(c.path('results', f'map_{s}.npz')); L, Rh, I = z['lams'], z['rhos']*100, z['ILR']
    cs = ax[k].contourf(L, Rh, I, levels=np.arange(1.4, 4.01, 0.2), cmap='Blues', extend='both')
    cl = ax[k].contour(L, Rh, I, levels=np.arange(1.6, 4.01, 0.4), colors='k', linewidths=0.6); ax[k].clabel(cl, fmt='%.1f', fontsize=7)
    ax[k].contourf(L, Rh, np.isnan(I).astype(float), levels=[0.5, 1.5], colors=['0.85'])
    ax[k].plot(85, 7.7, 'r*', ms=9); ax[k].set_xlabel('First-year flat price λ (US$/MWh)'); ax[k].set_title(NAME[s], fontsize=9)
ax[0].set_ylabel('Discount rate ρ (% nominal)'); f.colorbar(cs, ax=ax, label='NPV-optimal ILR*', shrink=0.9)
f.savefig(os.path.join(FD, 'fig_decision_map.pdf'), bbox_inches='tight'); f.savefig(os.path.join(FD, 'fig_decision_map.png'), dpi=200, bbox_inches='tight'); plt.close(f)

# Fig 3: duck curve, two framings
f, ax = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
for k, s in enumerate(('monteria', 'madrid')):
    rows = pd.DataFrame(R[s]['duck']['rows'])
    for comp, st, lab in (('equal_average', 'o-', 'same mean price (85)'), ('equal_capture', 's--', 'same ILR-1 capture price')):
        d = rows[rows.comp == comp].sort_values('cf')
        ax[k].plot(d.cf, d['ILR_0.077'], st, color='#1f4e8c', ms=4, lw=1.4, label=lab+', ρ=7.7 %')
        ax[k].plot(d.cf, d['ILR_0.12'], st, color='#c0504d', ms=3, lw=1, alpha=0.8, label=lab+', ρ=12 %')
    ax[k].axvline(R[s]['duck']['cf_hist'], color='0.5', ls=':', lw=1); ax[k].text(R[s]['duck']['cf_hist'], 1.45, ' historical', fontsize=7, color='0.4')
    ax[k].invert_xaxis(); ax[k].set_xlabel('Capture factor of an ILR = 1 plant (cannibalization →)'); ax[k].set_title(NAME[s], fontsize=9)
ax[0].set_ylabel('NPV-optimal ILR*'); ax[0].set_ylim(1.4, 3.0); f.legend(*ax[0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=2, loc='lower center', bbox_to_anchor=(0.5, -0.02)); f.tight_layout(rect=(0, 0.1, 1, 1))
f.savefig(os.path.join(FD, 'fig_duck.pdf')); f.savefig(os.path.join(FD, 'fig_duck.png'), dpi=200); plt.close(f)

# Fig 4: marginal vs average capture by year (historical)
f, ax = plt.subplots(figsize=(4.6, 3.2))
for s, mk, col in (('monteria', 'o', '#1f4e8c'), ('madrid', 's', '#c0504d')):
    d = pd.DataFrame(R[s]['marginal_by_year']); ax.scatter(d.capture_factor, d.ratio, marker=mk, s=18, color=col, label=f"{NAME[s].split(' ')[0]} (r = {R[s]['corr_cf_ratio']:.2f})")
    for _, r in d[d.year >= 2021].iterrows():
        if s == 'madrid': ax.annotate(int(r.year), (r.capture_factor, r.ratio), fontsize=6.5, xytext=(3, 2), textcoords='offset points')
ax.axhline(1, color='0.6', lw=0.8); ax.set_xlabel('Capture factor of the plant (year)'); ax.set_ylabel('Marginal / average capture price'); ax.legend(frameon=False, fontsize=7)
save(f, 'fig_marginal')

# Fig 5: robust choice
f, ax = plt.subplots(1, 2, figsize=(9, 3.0))
for k, s in enumerate(('monteria', 'madrid')):
    rb = R[s]['robust']; a2 = ax[k].twinx()
    ax[k].plot(ilr, rb['curve_mean'], color='#1f4e8c', lw=1.6); a2.plot(ilr, rb['curve_maxregret'], color='#c0504d', lw=1.4, ls='--')
    for key, col, lab in (('expected_ILR', '#1f4e8c', 'max E[NPV]'), ('minimax_ILR', '#c0504d', 'minimax regret'), ('central_ILR', '0.4', 'central scenario')):
        ax[k].axvline(rb[key], color=col, ls=':', lw=1, label=f'{lab} ({rb[key]:.2f})')
    ax[k].set_xlim(1, 3.5); ax[k].set_ylim(0, 1.1*max(rb['curve_mean'])); a2.set_ylim(0, 80); ax[k].legend(frameon=False, fontsize=6.5, loc='upper right')
    ax[k].set_xlabel('ILR'); ax[k].set_ylabel('Mean NPV, 9 scenarios (M US$)', color='#1f4e8c'); a2.set_ylabel('Max regret (M US$)', color='#c0504d'); ax[k].set_title(NAME[s], fontsize=9)
    a2.spines['right'].set_visible(True)
save(f, 'fig_robust')

# Fig 6: back-tests
f, ax = plt.subplots(1, 2, figsize=(9, 3.0), sharey=True)
for k, s in enumerate(('monteria', 'madrid')):
    d = pd.read_csv(c.path('results', f'{s}_backtest.csv'))
    ax[k].plot(d.year, d.flat_ILR, 'o-', color='0.6', ms=3, lw=1, label='decision map at (1+e)·capture price')
    ax[k].plot(d.year, d.ILR, 's', color='#1f4e8c', ms=4, label='optimum with the year\'s hourly prices')
    ax[k].axhline(R[s]['backtest']['ILR'], color='#c0504d', ls='--', lw=1, label='optimum over the whole history')
    ax[k].set_title(NAME[s], fontsize=9); ax[k].set_xlabel('Price year (repeated for 20 years)'); ax[k].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
ax[0].set_ylabel('NPV-optimal ILR*'); ax[0].legend(frameon=False, fontsize=6.5, loc='upper left')
save(f, 'fig_backtest')
print('ok', sorted(os.listdir(FD)))
