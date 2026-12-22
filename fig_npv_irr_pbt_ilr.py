"""Figure 3 of U-1 (and its Madrid twin): NPV, IRR and discounted payback time against the inverter load ratio
(ILR = P_dc / 100 MW POI) for three average first-year prices (50, 85 and 175 US$/MWh, indexed at e = 2.5 %/yr).
Same corrected model as make_paper_figures.py / pv_sizing_madrid.py:
  cash flow in year t (t = 1..20): (W*lam - OPEX)*(1+e)^(t-1), discounted at i = 7.7 %  ->  NPV = cf/CRFe - CAPEX
  discounted PBT = first (fractional) year in which the cumulative discounted cash flow reaches CAPEX (blank if > 20 y).
Marks: circle = 1st best (max NPV), square = 2nd best (smallest size with NPV >= 95 % of max).
Usage:  python fig_npv_irr_pbt_ilr.py monteria  colA.npy                                   fig_npv_irr_pbt_monteria
        python fig_npv_irr_pbt_ilr.py madrid    PpvuMadridSarah20052023_localtime17years.inc fig_npv_irr_pbt_madrid"""
import sys, re, csv, numpy as np, numpy_financial as npf, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

site, src, out = sys.argv[1], sys.argv[2], sys.argv[3]
if src.endswith('.npy'):
    pv = np.load(src) / 120e6                       # column A of PVsizing.xlsx: 120 MWdc hourly output in W
else:
    pv = np.array([float(x) for x in re.findall(r't\d+\s+([-0-9.eE]+)', open(src).read().replace('\r', '\n'))])
NY = len(pv) // 8760
POI, i, e, n = 100.0, 0.077, 0.025, 20
Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5
P = np.arange(100, 451)                              # MWdc, ILR 1.00 - 4.50
W = np.array([np.minimum(pv*p, POI).sum()/NY for p in P])        # MWh/yr injected
capex = (Cpv*P + Cinv*POI)*1e3*SC; opex = OM*P*1e3
g = (1+e)**np.arange(n) / (1+i)**np.arange(1, n+1)                # discounted escalation factors, years 1..n
cum = np.cumsum(g)

def dpbt(cf, cap):
    if cf <= 0: return np.nan
    c = cf*cum
    k = np.argmax(c >= cap)
    if c[k] < cap: return np.nan
    prev = c[k-1] if k else 0.0
    return k + (cap - prev)/(c[k] - prev)

PRICES = (50, 85, 175)
COL = {50: '#257de0', 85: '#f47230', 175: '#00b894'}   # validated categorical slots 1-3
rows, res = [], {}
for lam in PRICES:
    cf = W*lam - opex
    npv = (cf*cum[-1] - capex)/1e6
    irr = np.array([npf.irr([-capex[j]] + list(cf[j]*(1+e)**np.arange(n))) if cf[j] > 0 else np.nan for j in range(len(P))])
    pb = np.array([dpbt(cf[j], capex[j]) for j in range(len(P))])
    k1 = int(npv.argmax()); k2 = int(np.argmax(npv >= 0.95*npv[k1]))
    res[lam] = dict(npv=npv, irr=100*irr, pb=pb, k1=k1, k2=k2)
    for tag, k in (('1st best', k1), ('2nd best', k2)):
        rows.append(dict(site=site, price=lam, design=tag, P_MWdc=int(P[k]), ILR=P[k]/POI, CAPEX_MUSD=capex[k]/1e6,
                         NPV_MUSD=npv[k], IRR_pct=100*irr[k], DPBT_yr=pb[k], clip_pct=100*(1 - W[k]/(pv.sum()/NY*P[k]))))
with open(out + '.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
ilr = P/POI
fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
for lam in PRICES:
    d, c = res[lam], COL[lam]
    for a, y in zip(ax, (d['npv'], d['irr'], d['pb'])):
        a.plot(ilr, y, color=c, lw=2, label=f'{lam} US$/MWh')
        a.plot(ilr[d['k1']], y[d['k1']], 'o', ms=8, color=c, mec='white', mew=1.5, zorder=5)
        a.plot(ilr[d['k2']], y[d['k2']], 's', ms=8, color=c, mec='white', mew=1.5, zorder=5)
ax[0].axhline(0, color='#555', lw=.8)
titles = ('NPV (M US$)', 'IRR (%)', 'Discounted payback time (years)')
for a, t in zip(ax, titles):
    a.set_title(t, loc='left', fontsize=9.5); a.set_xlabel('Inverter load ratio, ILR = P$_{dc}$ / 100 MW')
    a.grid(axis='y', color='#ddd', lw=.6); a.set_xlim(1, 4.5)
ax[0].set_ylim(bottom=min(-60, ax[0].get_ylim()[0]))
ax[2].set_ylim(0, 20)
h = [plt.Line2D([], [], color=COL[l], lw=2) for l in PRICES] + \
    [plt.Line2D([], [], ls='', marker='o', color='#555', ms=7), plt.Line2D([], [], ls='', marker='s', color='#555', ms=7)]
fig.legend(h, [f'{l} US$/MWh' for l in PRICES] + ['1st best (max NPV)', '2nd best (≥ 95 % of max NPV)'],
           loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(.5, -.02))
fig.suptitle({'monteria': 'Montería, Colombia', 'madrid': 'Madrid, Spain'}.get(site, site), x=.01, ha='left', fontsize=10, fontweight='bold')
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=160)
for r_ in rows: print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r_.items()})
