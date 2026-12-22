"""U-1 OnlyPV, future 2028-2047 (built 2027): TMY PV repeated every year, hourly price = UPME annual marginal cost x
historical (2005-2023, real) month-hour shape. Real 2024 US$, real discount 5.07 %, 20 years.
Price cases: UPME-23/37 (PIEG 2023-2037, Escenario 1), UPME-25/39 (PIEG 2025-2039, referencia, capped at the scarcity
price), each without and with a duck curve (solar-hour prices fall so that the ILR=1 capture factor goes from the
historical value to 0.80 in 2040, flat afterwards). Assumes UPME values are constant US$."""
import numpy as np, pandas as pd, numpy_financial as npf, csv
exec(open('pv_sizing_historical_prices.py').read())          # defines p (US$2024/MWh, hourly 2005-23) and yr
tmy = pd.read_csv('tmy_pv_monteria.csv').pv_pu.values
idx = pd.date_range('2023-01-01', periods=8760, freq='h'); M, H = idx.month.values, idx.hour.values
# historical month-hour shape, relative to each year's mean
d = pd.DataFrame({'p': p, 'y': yr, 'ts': pd.date_range('2005-01-01', periods=len(p), freq='h')})
d['rel'] = d.p / d.groupby('y').p.transform('mean'); d['m'] = d.ts.dt.month; d['h'] = d.ts.dt.hour
shape = d.groupby(['m', 'h']).rel.mean().unstack().values      # 12 x 24
base = shape[M-1, H]; base /= base.mean()
years = np.arange(2028, 2048)
e1 = dict(zip(range(2023, 2038), [44.7, 35.2, 30.9, 27.5, 28.6, 34.3, 40.2, 44.3, 49.7, 44.4, 43.2, 48.7, 51.2, 43.2, 46.2]))
ref = {2028: 64.62, 2029: 59.56, 2030: 62.41, 2031: 62.70, 2032: 72.81, 2033: 99.25, 2034: 118.16, 2035: 156.28,
       2036: 214.63, 2037: 326.68, 2038: 584.11, 2039: 657.50}
CAP = 234.0                                   # scarcity activation price ~951 COP/kWh (jul-2024) / 4071
A = {'UPME-23/37': np.array([e1.get(y, np.mean([e1[k] for k in range(2033, 2038)])) for y in years]),
     'UPME-25/39': np.array([min(ref.get(y, ref[2039]), CAP) for y in years])}
s = tmy / tmy.mean()
cf_hist = (base*tmy).sum()/tmy.sum()
def duck_shape(target):                        # price shape with ILR=1 capture factor = target, mean kept at 1
    if target >= cf_hist: return base
    lo, hi = 0.0, 5.0
    for _ in range(60):
        k = (lo+hi)/2; sh = base*np.exp(-k*s); sh /= sh.mean()
        if (sh*tmy).sum()/tmy.sum() > target: lo = k
        else: hi = k
    return sh
tgt = np.interp(years, [2028, 2040], [cf_hist, 0.80])
POI, r, n = 100.0, (1.077/1.025) - 1, 20
Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5
P = np.arange(50, 501)
capex = (Cpv*P + Cinv*POI)*1e3*SC; opex = OM*P*1e3
inj = np.minimum(np.outer(P, tmy), POI)                         # MW, 8760 per size
disc = (1 + r) ** -np.arange(1, n + 1)
hurdle = 1.15/1.025 - 1
res = []
for case, Ay in A.items():
    for duck in (False, True):
        rev = np.zeros((len(P), n))
        for k, y in enumerate(years):
            sh = duck_shape(tgt[k]) if duck else base
            rev[:, k] = inj @ (Ay[k]*sh)
        cf = rev - opex[:, None]
        npv = cf @ disc - capex
        kk = npv.argmax()
        first = P[np.argmax(npv >= 0.95*npv[kk])] if npv[kk] > 0 else None
        m = np.array([npf.irr(np.r_[-c, f]) if f.sum() > 0 else -1 for c, f in zip(np.diff(capex), np.diff(cf, axis=0))])
        ok = np.where(m >= hurdle)[0]; second = P[ok.max()+1] if ok.size else None
        W = inj.sum(1)
        for rule, pp in (('opt', P[kk] if npv[kk] > 0 else None), ('first', first), ('second', second)):
            if pp is None: res.append(dict(case=case, duck=duck, rule=rule, P=None)); continue
            j = pp - P[0]; irr = npf.irr(np.r_[-capex[j], cf[j]])
            lev = (rev[j] @ disc) / (W[j]*disc.sum())          # levelized capture price
            res.append(dict(case=case, duck=duck, rule=rule, P=int(pp), NPV=npv[j]/1e6, IRR=irr, lev_capture=lev,
                            LCOE=(capex[j]*r*(1+r)**n/((1+r)**n-1) + opex[j])/W[j]))
with open('future_results.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=['case', 'duck', 'rule', 'P', 'NPV', 'IRR', 'lev_capture', 'LCOE']); w.writeheader()
    for x in res: w.writerow({k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()})
print('historical capture factor of shape (ILR=1): %.3f' % cf_hist)
for c, a in A.items(): print(c, 'mean annual price 2028-47: %.1f' % a.mean(), ' 2028:', a[0], ' 2040:', a[12])
for x in res:
    if x['P'] is None: print(f"{x['case']:11s} duck={x['duck']!s:5s} {x['rule']:6s}  none"); continue
    print(f"{x['case']:11s} duck={x['duck']!s:5s} {x['rule']:6s} {x['P']:4d} MWdc  NPV {x['NPV']:7.1f}  IRR {100*x['IRR']:5.1f}%  lev.capture {x['lev_capture']:6.1f}  LCOE {x['LCOE']:5.1f}")
