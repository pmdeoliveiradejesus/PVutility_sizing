"""U-1 OnlyPV, historical back-test: what if the plant had been built in 2005?
Hourly XM spot price 2005-2023 (COP/kWh, nominal) deflated with DANE CPI to 2024 pesos and converted at the 2024 TRM,
paired hour by hour with PVGIS-ERA5 Monteria output (colA.npy, 120 MWdc). Real terms: discount at the real rate
ir = (1.077/1.025) - 1 = 5.07 %, no price escalation. Year 20 = mean of the 19 historical years."""
import numpy as np, pandas as pd, numpy_financial as npf, csv
# DANE CPI, annual change December-December (%)
CPI = {2005: 4.85, 2006: 4.48, 2007: 5.69, 2008: 7.67, 2009: 2.00, 2010: 3.17, 2011: 3.73, 2012: 2.44, 2013: 1.94, 2014: 3.66,
       2015: 6.77, 2016: 5.75, 2017: 4.09, 2018: 3.18, 2019: 3.80, 2020: 1.61, 2021: 5.62, 2022: 13.12, 2023: 9.28, 2024: 5.20}
TRM = 4071.0                     # COP/USD, 2024 average (assumption; BtM-09 uses 3 915)
def to2024(y):                   # annual-average index ratio, mid-year approximation
    f = np.prod([1 + CPI[k]/100 for k in range(y + 1, 2025)])
    return f * np.sqrt((1 + CPI[y]/100) / (1 + CPI[2024]/100))
d = pd.read_csv('precio_bolsa_horario_2005_2023.csv', parse_dates=['timestamp_local'])
yr = d.timestamp_local.dt.year.values
p = d.precio_cop_kwh.values * np.array([to2024(y) for y in yr]) * 1000 / TRM      # US$2024/MWh
u = np.load('colA.npy') / 120e6
assert len(u) == len(p)
POI, i, e, n = 100.0, 0.077, 0.025, 20
r = (1 + i)/(1 + e) - 1
Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5
years = np.arange(2005, 2024)
P = np.arange(50, 501)
rev = np.zeros((len(P), len(years))); en = np.zeros_like(rev)
for j, pp in enumerate(P):
    inj = np.minimum(u*pp, POI)
    for k, y in enumerate(years):
        m = yr == y; en[j, k] = inj[m].sum(); rev[j, k] = (inj[m]*p[m]).sum()
capex = (Cpv*P + Cinv*POI)*1e3*SC; opex = OM*P*1e3
cf = rev - opex[:, None]                                   # real US$ per historical year
cf20 = np.hstack([cf, cf.mean(1, keepdims=True)])          # year 20 = mean year
disc = (1 + r) ** -np.arange(1, n + 1)
npv = cf20 @ disc - capex
irr = np.array([npf.irr(np.r_[-c, f]) for c, f in zip(capex, cf20)])
def rules(npvv, cfv):
    k = npvv.argmax(); first = P[np.argmax(npvv >= 0.95*npvv[k])] if npvv[k] > 0 else None
    dc = np.diff(cfv, axis=0); dk = np.diff(capex)
    m = np.array([npf.irr(np.r_[-c, f]) if f.sum() > 0 else -1 for c, f in zip(dk, dc)])
    ok = np.where(m >= (1.15/1.025 - 1))[0]   # 15 % nominal hurdle = 12.2 % real
    second = P[ok.max() + 1] if ok.size else None
    return P[k], first, second
opt, first, second = rules(npv, cf20)
mean_p = np.array([p[yr == y].mean() for y in years])
cap = rev / en
out = dict(opt=opt, first=first, second=second)
print('Built in 2005 (historical cash flows, real 2024 US$):')
for name, pp in out.items():
    if pp is None: print('  ', name, 'none'); continue
    j = pp - P[0]
    lc = (capex[j]*r*(1+r)**n/((1+r)**n-1) + opex[j]) / en[j].mean()
    print(f"  {name:6s} {pp} MWdc  NPV {npv[j]/1e6:6.1f} M  IRR(real) {100*irr[j]:5.1f} %  capture price {rev[j].sum()/en[j].sum():6.1f}  LCOE(real) {lc:5.1f}")
print('Mean real price 2005-23: %.1f  |  capture price for 240 MWdc: %.1f' % (mean_p.mean(), rev[240-50].sum()/en[240-50].sum()))
# year-by-year: optimum if that year's prices repeated for 20 years
rows = []
for k, y in enumerate(years):
    npvy = cf[:, k:k+1] @ np.ones((1, n)) @ disc - capex
    o, f1, s2 = rules(npvy, np.repeat(cf[:, k:k+1], n, axis=1))
    rows.append(dict(year=int(y), mean_price=mean_p[k], capture_240=cap[240-50, k], capture_326=cap[326-50, k],
                     capture_factor_240=cap[240-50, k]/mean_p[k], opt=o, first=f1, second=s2))
with open('historical_by_year.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader()
    for rr in rows: w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in rr.items()})
print(f"{'year':>4} {'mean':>6} {'cap240':>6} {'cf240':>5} {'opt':>4} {'1st':>4} {'2nd':>4}")
for rr in rows:
    print(f"{rr['year']:>4} {rr['mean_price']:6.1f} {rr['capture_240']:6.1f} {rr['capture_factor_240']:5.2f} {str(rr['opt']):>4} {str(rr['first']):>4} {str(rr['second']):>4}")
