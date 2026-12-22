"""Case study 2 (Madrid, Spain): same method and costs as the Colombian case (U-1).
PV: PVGIS-SARAH3 hourly output per kWp (2007-2023 for the back-test, TMY repeated 2028-2047 for the future).
Prices: OMIE day-ahead Spain 2007-2023 (HIST-07/23, nominal EUR, deflated with Spanish CPI to 2024 EUR) and the
future series SRM-27/47 and TYNDP-27/47 (constant 2024 EUR) of BtM-02. Conversion 1.1 US$/EUR. POI = 100 MW."""
import re, csv, json, numpy as np, numpy_financial as npf
def rd(f): return np.array([float(x) for x in re.findall(r't\d+\s+([-0-9.eE]+)', open(f).read().replace('\r', '\n'))])
FX, POI = 1.1, 100.0
i, e, n = 0.077, 0.025, 20; r = (1+i)/(1+e) - 1
Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5
crf = i*(1+i)**n/((1+i)**n-1); crfe = (1+e)*r*(1+r)**n/((1+r)**n-1)
P = np.arange(50, 601)
capex = (Cpv*P + Cinv*POI)*1e3*SC; opex = OM*P*1e3
# Spanish CPI (INE), annual change December-December, % -- to be verified against INE
CPI = {2007: 4.2, 2008: 1.4, 2009: 0.8, 2010: 3.0, 2011: 2.4, 2012: 2.9, 2013: 0.3, 2014: -1.0, 2015: 0.0, 2016: 1.6,
       2017: 1.1, 2018: 1.2, 2019: 0.8, 2020: -0.5, 2021: 6.5, 2022: 5.7, 2023: 3.1, 2024: 2.8}
def to2024(y):
    return np.prod([1 + CPI[k]/100 for k in range(y+1, 2025)]) * np.sqrt((1 + CPI[y]/100)/(1 + CPI[2024]/100))
def rules(npv):
    k = npv.argmax()
    if npv[k] <= 0: return None, None
    return int(P[k]), int(P[np.argmax(npv >= 0.95*npv[k])])
out = {}
# ---------- 1. flat price sweep (first-year price indexed at e) on the 2007-2023 PV series
pv = rd('PpvuMadridSarah20052023_localtime17years.inc'); NY = len(pv)//8760
W = np.array([np.minimum(pv*p, POI).sum()/NY for p in P]); Wraw = pv.sum()/NY*P
sweep = []
for lam in range(10, 201, 5):
    cf = W*lam - opex; npv = cf/crfe - capex; o, s2 = rules(npv)
    row = dict(lam=lam, opt=o, second=s2)
    for key, pp in (('opt', o), ('second', s2)):
        if pp: j = pp - P[0]; row[key+'_LCOE'] = (capex[j]*crfe + opex[j])/W[j]; row[key+'_NPV'] = npv[j]/1e6; row[key+'_clip'] = 1 - W[j]/Wraw[j]; \
               row[key+'_IRR'] = npf.irr([-capex[j]] + [cf[j]*(1+e)**t for t in range(n)])
    sweep.append(row)
with open('madrid_sizing_vs_price.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=sorted({k for r_ in sweep for k in r_}, key=lambda x: (x != 'lam', x))); w.writeheader(); w.writerows(sweep)
j = int(np.argmin([(capex[q]*crfe+opex[q])/W[q] for q in range(len(P))])); out['lcoe_min'] = dict(P=int(P[j]), LCOE=(capex[j]*crfe+opex[j])/W[j])
out['yield'] = pv.sum()/NY; out['cf'] = pv.sum()/NY/8760; out['peak_pu'] = float(pv.max())
# ---------- 2. historical back-test 2007-2023, real 2024 US$
lam = rd('lambda_spain_localtime_17years.inc') * 1000          # EUR/MWh nominal
years = np.arange(2007, 2024)
p = np.concatenate([lam[k*8760:(k+1)*8760]*to2024(y)*FX for k, y in enumerate(years)])
inj = np.minimum(np.outer(P, pv), POI)
rev = np.stack([inj[:, k*8760:(k+1)*8760] @ p[k*8760:(k+1)*8760] for k in range(NY)], 1)
en = np.stack([inj[:, k*8760:(k+1)*8760].sum(1) for k in range(NY)], 1)
cf_h = rev - opex[:, None]
cf20 = np.hstack([cf_h, np.repeat(cf_h.mean(1, keepdims=True), n - NY, 1)])   # years 18-20 = mean year
disc = (1+r) ** -np.arange(1, n+1)
npv_h = cf20 @ disc - capex; o, s2 = rules(npv_h)
mean_p = np.array([p[k*8760:(k+1)*8760].mean() for k in range(NY)])
j240 = 240 - P[0]
out['hist'] = dict(opt=o, second=s2, mean_price=float(mean_p.mean()), capture_240=float(rev[j240].sum()/en[j240].sum()),
                   NPV_opt=float(npv_h[o-P[0]]/1e6) if o else None, NPV_second=float(npv_h[s2-P[0]]/1e6) if s2 else None)
by = []
for k, y in enumerate(years):
    npvy = cf_h[:, k]*(disc.sum()) - capex; oy, sy = rules(npvy)
    by.append(dict(year=int(y), mean_price=mean_p[k], capture_240=rev[j240, k]/en[j240, k], capture_factor_240=rev[j240, k]/en[j240, k]/mean_p[k], opt=oy, second=sy))
with open('madrid_historical_by_year.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(by[0])); w.writeheader(); w.writerows(by)
# ---------- 3. future 2028-2047: TMY + SRM-27/47 and TYNDP-27/47 (constant 2024 EUR)
pvf = rd('PpvuMadridSarah20052023_localtimefuturo_tmy.inc'); injf = np.minimum(np.outer(P, pvf[:8760]), POI)
fut = {}
for name, fn in (('SRM-27/47', 'lambda_spain_localtime_futuro_tmy.inc'), ('TYNDP-27/47', 'lambda_spain_localtime_futuro_tyndp.inc')):
    pf = rd(fn)*1000*FX
    revf = np.stack([injf @ pf[k*8760:(k+1)*8760] for k in range(n)], 1)
    cff = revf - opex[:, None]; npvf = cff @ disc - capex; o, s2 = rules(npvf)
    Wf = injf.sum(1)
    d = dict(mean_price=float(pf.mean()), opt=o, second=s2)
    for key, pp in (('opt', o), ('second', s2)):
        if pp: jj = pp - P[0]; d[key+'_NPV'] = float(npvf[jj]/1e6); d[key+'_lev_capture'] = float((revf[jj] @ disc)/(Wf[jj]*disc.sum()))
    jj = 240 - P[0]; d['lev_capture_240'] = float((revf[jj] @ disc)/(Wf[jj]*disc.sum())); d['best_NPV'] = float(npvf.max()/1e6)
    fut[name] = d
out['future'] = fut
json.dump(out, open('madrid_results.json', 'w'), indent=1, default=float)
print(json.dumps(out, indent=1, default=lambda x: round(float(x), 3)))
print('sweep:'); [print(s['lam'], s['opt'], s['second'], round(s.get('second_LCOE', np.nan), 1)) for s in sweep if s['lam'] in (30, 40, 50, 60, 75, 85, 100, 125, 150, 175, 200)]
print('by year:'); [print(b['year'], round(b['mean_price'], 1), round(b['capture_240'], 1), round(b['capture_factor_240'], 2), b['opt'], b['second']) for b in by]
