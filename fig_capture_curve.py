"""Summary figure: optimum and 1st best vs the price captured by the plant. Lines = flat-price curve;
dots = each historical year 2005-2023 (XM, real 2024 US$); stars = future UPME cases 2028-2047."""
import pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
c = pd.read_csv('sizing_vs_price.csv'); h = pd.read_csv('historical_by_year.csv'); f = pd.read_csv('future_results.csv')
fig, ax = plt.subplots(figsize=(7.4, 4.7))
ax.plot(c.lam, c.opt, color='#cc0000', lw=2, label='1st best: optimum (max NPV)')
ax.plot(c.lam, c['first'], color='#2a6fb0', lw=2, label='2nd best (≥ 95 % of max NPV)')
ax.scatter(h.capture_240, h.opt, color='#cc0000', s=22, alpha=.8, label='Historical years 2005-2023')
ax.scatter(h.capture_240, h['first'], color='#2a6fb0', s=22, marker='s', alpha=.8)
lab = {('UPME-23/37', False): 'UPME-23/37', ('UPME-25/39', False): 'UPME-25/39', ('UPME-25/39', True): 'UPME-25/39 + duck'}
for (case, duck), t in lab.items():
    g = f[(f.case == case) & (f.duck == duck)].set_index('rule')
    x = g.loc['opt', 'lev_capture']
    ax.scatter([x], [g.loc['opt', 'P']], marker='*', s=170, color='#cc0000', edgecolor='k', zorder=4)
    ax.scatter([x], [g.loc['first', 'P']], marker='*', s=170, color='#2a6fb0', edgecolor='k', zorder=4)
    ax.annotate(t, (x, g.loc['opt', 'P']), textcoords='offset points', xytext=(-30, 9), fontsize=8)
ax.scatter([], [], marker='*', s=120, color='w', edgecolor='k', label='Future UPME cases 2028-2047')
ax.axvspan(10, 43, color='#eee'); ax.text(13, 330, 'NPV < 0\nfor any size\n(UPME-23/37\n+ duck lands here)', fontsize=7.5, color='#555')
ax.axvline(85, color='#888', ls='--', lw=1); ax.text(86, 360, 'PPA 85', fontsize=8, color='#555')
ax.set_xlim(10, 200); ax.set_ylim(100, 380); ax.grid(alpha=.3)
ax.set_xlabel('Levelized price captured by the plant (US$/MWh)'); ax.set_ylabel('PV size (MWdc), POI = 100 MW')
ax.set_title('PV size vs captured price: flat-price rule, history and UPME futures'); ax.legend(fontsize=7.5, loc='lower right')
fig.tight_layout(); fig.savefig('fig_capture_summary.pdf'); fig.savefig('capture_curve_summary.png', dpi=150)
