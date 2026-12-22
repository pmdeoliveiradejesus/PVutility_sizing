"""Figures and numbers for SizingCordobaOnlyPV_v2 (U-1). Corrected model: inverter cost in every size, IRR over 20 years
with 2.5 % escalation (consistent with CRFe), PBT = CAPEX / net annual cash flow, LCOE = (CAPEX*CRFe + OPEX)/W (escalated energy, comparable with the first-year price)."""
import numpy as np, pandas as pd, numpy_financial as npf, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': .3})
u = np.load('colA.npy') / 120e6; NY, POI = 19, 100.0
i, e, n = 0.077, 0.025, 20; Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5
crf = i*(1+i)**n/((1+i)**n-1); ir = (i-e)/(1+e); crfe = (1+e)*ir*(1+ir)**n/((1+ir)**n-1)
def k(P, lam):
    W = np.minimum(u*P, POI).sum()/NY; Wr = u.sum()/NY*P
    capex = (Cpv*P + Cinv*POI)*1e3*SC; opex = OM*P*1e3; cf = W*lam - opex
    return dict(P=P, W=W/1e3, clip=1-W/Wr, capex=capex/1e6, NPV=(cf/crfe-capex)/1e6,
                IRR=npf.irr([-capex]+[cf*(1+e)**t for t in range(n)]), PBT=capex/cf, LCOE=(capex*crfe+opex)/W, rev=W*lam/1e6)
N = {}
N['crf'], N['crfe'] = crf, crfe
N['yield_19y'] = u.sum()/NY; N['cf'] = u.sum()/NY/8760; N['hsp'] = u.sum()/NY/365
for P in (240, 326, 315): N[f'k175_{P}'] = k(P, 175)
# Fig: NPV, IRR, clipping vs size at 175
Ps = np.arange(120, 421, 2); K = [k(P, 175) for P in Ps]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
npv = np.array([x['NPV'] for x in K]); ax[0].plot(Ps, npv, color='#cc0000', lw=2)
ax[0].axhline(0.95*npv.max(), color='#2a6fb0', ls=':', lw=1.2); ax[0].text(125, 0.95*npv.max()+4, '95 % of max NPV', color='#2a6fb0', fontsize=8)
for P, c, t in ((326, '#cc0000', '1st best (optimum) 326'), (240, '#2a6fb0', '2nd best 240')):
    ax[0].axvline(P, color=c, ls='--', lw=1); ax[0].text(P+3, npv.min()+10, t, color=c, fontsize=8, rotation=90)
ax[0].set_xlabel('PV size (MWdc)'); ax[0].set_ylabel('NPV (M US$)'); ax[0].set_title('NPV, average price 175 US$/MWh')
ax[1].plot(Ps, [100*x['IRR'] for x in K], color='#444', lw=2, label='IRR'); ax[1].set_ylabel('IRR (%)')
a2 = ax[1].twinx(); a2.plot(Ps, [100*x['clip'] for x in K], color='#e69138', lw=2); a2.set_ylabel('Clipped energy (%)', color='#e69138'); a2.grid(False)
for P in (240, 326): ax[1].axvline(P, color='#888', ls='--', lw=1)
ax[1].set_xlabel('PV size (MWdc)'); ax[1].set_title('IRR (black) and clipping (orange)')
fig.tight_layout(); fig.savefig('fig_npv_irr_175.pdf')
# Fig: clipping on a clear day
t = pd.date_range('2005-01-01', periods=len(u), freq='h'); day = u.reshape(-1, 24)[:6939].sum(1).argmax(); h = np.arange(24)
fig, ax = plt.subplots(figsize=(5.2, 3.2)); ud = u[day*24:(day+1)*24]
for P, c in ((240, '#2a6fb0'), (326, '#cc0000')):
    ax.plot(h, ud*P, color=c, ls=':', lw=1.2); ax.plot(h, np.minimum(ud*P, POI), color=c, lw=2, label=f'{P} MWdc')
ax.axhline(POI, color='k', lw=1); ax.text(0.5, 103, 'POI 100 MW', fontsize=8)
ax.set_xlabel('Hour'); ax.set_ylabel('MW'); ax.set_title(f'Clipping on {t[day*24].date()} (dotted: DC output)'); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig('fig_clipping_day.pdf'); N['clip_day'] = str(t[day*24].date())
# Fig: optimum and 1st best vs price, plus LCOE
c = pd.read_csv('sizing_vs_price.csv')
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].plot(c.lam, c.opt, color='#cc0000', lw=2, label='1st best: optimum (max NPV)'); ax[0].plot(c.lam, c['first'], color='#2a6fb0', lw=2, label='2nd best (≥ 95 % of max NPV)')
ax[0].axvspan(10, 42.5, color='#eee'); ax[0].text(12, 300, 'NPV < 0\nfor any size', fontsize=8, color='#555'); ax[0].axhline(100, color='#888', lw=1)
for x, tt in ((85, 'PPA ≈ 85'), (175, 'XM 2024 ≈ 175')): ax[0].axvline(x, color='#888', ls='--', lw=1); ax[0].text(x+2, 110, tt, fontsize=8, rotation=90, color='#555')
ax[0].set_xlabel('Average selling price, first year (US$/MWh)'); ax[0].set_ylabel('PV size (MWdc)'); ax[0].legend(fontsize=8, loc='lower right'); ax[0].set_ylim(0, 380)
ax[1].plot(c.lam, c.opt_LCOE, color='#cc0000', lw=2); ax[1].plot(c.lam, c.first_LCOE, color='#2a6fb0', lw=2)
ax[1].set_xlabel('Average selling price, first year (US$/MWh)'); ax[1].set_ylabel('Asset LCOE, escalated (US$/MWh)'); ax[1].set_ylim(38, 62)
ax[1].plot(c.lam, c.lam, color='#444', ls=':', lw=1.2); ax[1].text(62, 59, 'LCOE = first-year price\n(NPV = 0)', fontsize=8, color='#444')
fig.tight_layout(); fig.savefig('fig_sizing_vs_price.pdf')
rows = []
for lam in (50, 75, 85, 100, 125, 150, 175, 200):
    r = c[c.lam == lam].iloc[0]; ko, kf = k(int(r.opt), lam), k(int(r['first']), lam)
    rows.append(dict(lam=lam, opt=ko, first=kf))
N['table_price'] = rows
# Fig: historical prices
h = pd.read_csv('historical_by_year.csv')
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.bar(h.year-0.2, h.mean_price, 0.4, color='#bbb', label='Mean spot price'); ax.bar(h.year+0.2, h.capture_240, 0.4, color='#e69138', label='Price captured (240 MWdc)')
ax.set_xticks(h.year[::2]); ax.set_ylabel('US$2024/MWh'); ax.set_title('XM spot price 2005-2023 (real 2024 US$)'); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig('fig_hist_prices.pdf')
N['hist'] = dict(mean=float(h.mean_price.mean()), cap_min=float(h.capture_factor_240.min()), cap_max=float(h.capture_factor_240.max()),
                 opt_min=int(h.opt.min()), opt_max=int(h.opt.max()), first_min=int(h['first'].min()), first_max=int(h['first'].max()))
# Fig: UPME price paths
years = np.arange(2028, 2048)
e1 = dict(zip(range(2023, 2038), [44.7, 35.2, 30.9, 27.5, 28.6, 34.3, 40.2, 44.3, 49.7, 44.4, 43.2, 48.7, 51.2, 43.2, 46.2]))
ref = {2028: 64.62, 2029: 59.56, 2030: 62.41, 2031: 62.70, 2032: 72.81, 2033: 99.25, 2034: 118.16, 2035: 156.28, 2036: 214.63, 2037: 326.68, 2038: 584.11, 2039: 657.50}
a1 = [e1.get(y, np.mean([e1[q] for q in range(2033, 2038)])) for y in years]; a2r = [ref.get(y, ref[2039]) for y in years]; a2 = [min(v, 234) for v in a2r]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.plot(years, a1, color='#2a6fb0', lw=2, marker='o', ms=3, label='UPME-23/37 (PIEG 2023-2037, Esc. 1)')
ax.plot(years, a2, color='#cc0000', lw=2, marker='o', ms=3, label='UPME-25/39 (PIEG 2025-2039, ref., capped)')
ax.plot([y for y in years if y <= 2039], [v for y, v in zip(years, a2r) if y <= 2039], color='#cc0000', ls=':', lw=1, label='UPME-25/39 uncapped')
ax.set_ylim(0, 300); ax.set_ylabel('Annual marginal cost (US$/MWh)'); ax.legend(fontsize=7.5); ax.set_title('Future price cases 2028-2047')
fig.tight_layout(); fig.savefig('fig_upme_paths.pdf')
json.dump(N, open('paper_numbers.json', 'w'), indent=1, default=float)
print(json.dumps({k: N[k] for k in ('yield_19y', 'cf', 'hsp', 'clip_day', 'hist')}, default=float, indent=0))
for P in (240, 326): print(P, {a: round(b, 3) for a, b in N[f'k175_{P}'].items()})
for r in rows: print(r['lam'], r['opt']['P'], round(r['opt']['NPV'], 1), round(100*r['opt']['IRR'], 1), round(r['opt']['LCOE'], 1), '|', r['first']['P'], round(r['first']['NPV'], 1), round(100*r['first']['IRR'], 1), round(r['first']['LCOE'], 1), round(100*r['first']['clip'], 1), round(r['first']['PBT'], 2))
