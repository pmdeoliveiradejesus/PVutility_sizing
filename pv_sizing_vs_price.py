"""U-1 OnlyPV: optimum, 1st best (smallest size within 5 % of max NPV) and 2nd best (largest size whose
last MW earns >= 15 % marginal IRR) versus the average selling price, 10-200 US$/MWh in 5-US$ steps.
Run from the github folder (needs colA.npy, created by pv_sizing_criteria.py)."""
import numpy as np, numpy_financial as npf, csv, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
u = np.load('colA.npy') / 120e6
POI, NY, i, e, n = 100.0, 19, 0.077, 0.025, 20
Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5
crf = i*(1+i)**n/((1+i)**n-1); ir = (i-e)/(1+e); crfe = (1+e)*ir*(1+ir)**n/((1+ir)**n-1)
P = np.arange(1, 601)
W = np.array([np.minimum(u*p, POI).sum()/NY for p in P]); Wraw = u.sum()/NY*P
capex = (Cpv*P + Cinv*POI)*1e3*SC; opex = OM*P*1e3
def irr(c0, f): return npf.irr([-c0] + [f*(1+e)**t for t in range(n)]) if f > 0 else np.nan
out = []
for lam in range(10, 201, 5):
    cf = W*lam - opex; npv = cf/crfe - capex; k = npv.argmax()
    r = dict(lam=lam, opt=int(P[k]) if npv[k] > 0 else None, NPVmax=npv[k]/1e6, first=None, second=None)  # None = no size has NPV > 0
    if npv[k] > 0:
        r['first'] = int(P[np.argmax(npv >= 0.95*npv[k])])
    # marginal IRR of each extra MW (energy cash flow only; inverter is a fixed cost)
    dcf = np.diff(cf); dcap = np.diff(capex)
    m = np.array([irr(c, f) for f, c in zip(dcf, dcap)])
    ok = np.where(m >= 0.15)[0]
    if ok.size: r['second'] = int(P[ok.max()+1])
    for key in ('opt', 'first', 'second'):
        p = r[key]
        if p: j = p-1; r[key+'_NPV'] = npv[j]/1e6; r[key+'_IRR'] = irr(capex[j], cf[j]); r[key+'_LCOE'] = (capex[j]*crfe+opex[j])/W[j]
    out.append(r)
keys = ['lam','opt','first','second','NPVmax','opt_IRR','first_IRR','second_IRR','opt_LCOE','first_LCOE','second_LCOE','first_NPV','second_NPV']
with open('sizing_vs_price.csv','w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader()
    for r in out: w.writerow({k:(round(v,4) if isinstance(v,float) else v) for k,v in r.items()})
L = np.array([r['lam'] for r in out]); g = lambda k: np.array([r.get(k) if r.get(k) else np.nan for r in out], float)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(L, g('opt'), color='#cc0000', lw=2.2, label='1st best: optimum (max NPV)')
ax[0].plot(L, g('first'), color='#2a6fb0', lw=2.2, label='2nd best (≥ 95 % of max NPV)')
ax[0].axhline(100, color='#888', lw=1); ax[0].text(12, 104, 'POI = 100 MW (ILR = 1)', fontsize=8, color='#555')
for x, t in ((85, 'PPA ≈ 85'), (175, 'XM 2024 ≈ 175')):
    ax[0].axvline(x, color='#888', ls='--', lw=1); ax[0].text(x+2, 20, t, fontsize=8, color='#555', rotation=90)
ax[0].set_xlabel('Average selling price (US$/MWh)'); ax[0].set_ylabel('PV size (MWdc)'); ax[0].set_title('Selected size vs price')
ax[0].legend(fontsize=8, loc='lower right'); ax[0].grid(alpha=.3); ax[0].set_ylim(0, 380)
ax[1].plot(L, g('opt_LCOE'), color='#cc0000', lw=2.2); ax[1].plot(L, g('first_LCOE'), color='#2a6fb0', lw=2.2)
ax[1].plot(L, L, color='#444', ls=':', lw=1.2); ax[1].text(52, 75, 'first-year price\n(LCOE = price: NPV = 0)', fontsize=8, color='#444')
ax[0].axvspan(10, 42.5, color='#eee'); ax[0].text(13, 330, 'NPV < 0\nfor any size', fontsize=8, color='#555')
ax[1].set_xlabel('Average selling price (US$/MWh)'); ax[1].set_ylabel('Asset LCOE (US$/MWh)'); ax[1].set_title('Asset LCOE of each choice'); ax[1].grid(alpha=.3); ax[1].set_ylim(38, 62)
fig.subplots_adjust(left=.07,right=.98,bottom=.13,top=.92,wspace=.25); plt.savefig('sizing_vs_price.png', dpi=150)
print(f"{'lam':>4} {'opt':>4} {'1st':>4} {'2nd':>4} {'NPVmax':>7} {'LCOEopt':>7} {'LCOE1':>6} {'LCOE2':>6}")
for r in out:
    print(f"{r['lam']:>4} {str(r['opt']):>4} {str(r['first']):>4} {str(r['second']):>4} {r['NPVmax']:7.1f} {r.get('opt_LCOE',np.nan):7.1f} {r.get('first_LCOE',np.nan):6.1f} {r.get('second_LCOE',np.nan):6.1f}")
