"""U-1 OnlyPV: NPV-optimal PV size behind a 100 MW POI (1-MW steps) and simple rules to pick a near-optimal size.
Run from the github folder:  python pv_sizing_criteria.py   (reads PVsizing.xlsx once, caches colA.npy)
Rules reported for each price:
  opt      : NPV-maximizing size
  eps5/eps2: smallest size with NPV >= (1-eps) * NPVmax  (eps = 5 % and 2 %)
  irr_m15  : largest size whose last MW still earns a marginal IRR >= 15 % (2x the 7.7 % discount rate)
"""
import os, numpy as np, numpy_financial as npf, csv
if not os.path.exists('colA.npy'):
    import openpyxl
    ws = openpyxl.load_workbook('PVsizing.xlsx', read_only=True, data_only=True)['Asses1']
    a = [r[0] or 0 for r in ws.iter_rows(min_row=38, max_row=166573, max_col=1, values_only=True)]
    np.save('colA.npy', np.array(a, float))
u = np.load('colA.npy') / 120e6           # column A = 120 MWdc plant, W -> per unit
POI, NY = 100.0, 19
i, e, n = 0.077, 0.025, 20
Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5   # US$/kW; inverter = POI; SC multiplier; US$/kW-yr
crf = i*(1+i)**n/((1+i)**n-1); ir = (i-e)/(1+e); crfe = (1+e)*ir*(1+ir)**n/((1+ir)**n-1)
P = np.arange(100, 501)                      # MWdc, 1-MW steps
W = np.array([np.minimum(u*p, POI).sum()/NY for p in P])      # MWh/yr injected
Wraw = u.sum()/NY*P
capex = (Cpv*P + Cinv*POI)*1e3*SC
opex = OM*P*1e3
rows = []
for lam in (50, 75, 100, 125, 150, 175, 200):
    cf = W*lam - opex
    npv = cf/crfe - capex
    k = npv.argmax()
    eps = {x: P[np.argmax(npv >= (1-x)*npv[k])] for x in (0.05, 0.02)}
    dcf, dcap = np.diff(cf), np.diff(capex)                   # marginal MW
    mirr = np.array([npf.irr([-c] + [f*(1+e)**t for t in range(n)]) if f > 0 else -1 for f, c in zip(dcf, dcap)])
    ok = np.where(mirr >= 0.15)[0]
    m15 = P[ok.max()+1] if ok.size else None
    def kp(p):
        j = int(p - P[0]); irr = npf.irr([-capex[j]] + [cf[j]*(1+e)**t for t in range(n)])
        return dict(P=int(p), NPV=npv[j]/1e6, IRR=irr, W=W[j]/1e3, clip=1-W[j]/Wraw[j], LCOE=(capex[j]*crfe+opex[j])/W[j], PBT=capex[j]/cf[j])
    for rule, p in (('opt', P[k]), ('eps2', eps[0.02]), ('eps5', eps[0.05]), ('irr_m15', m15)):
        if p is None: continue
        r = kp(p); r.update(lam=lam, rule=rule, NPV_loss_pct=100*(1-r['NPV']/(npv[k]/1e6))); rows.append(r)
with open('sizing_criteria_results.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['lam', 'rule', 'P', 'NPV', 'NPV_loss_pct', 'IRR', 'PBT', 'LCOE', 'W', 'clip']); w.writeheader()
    for r in rows: w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in w.fieldnames})
print(f"{'lam':>4} {'rule':>8} {'MWdc':>5} {'NPV M':>7} {'loss%':>6} {'IRR%':>5} {'PBT':>5} {'LCOE':>6} {'GWh':>6} {'clip%':>5}")
for r in rows:
    print(f"{r['lam']:>4} {r['rule']:>8} {r['P']:>5} {r['NPV']:7.1f} {r['NPV_loss_pct']:6.2f} {100*r['IRR']:5.1f} {r['PBT']:5.2f} {r['LCOE']:6.1f} {r['W']:6.1f} {100*r['clip']:5.1f}")
