"""U-1 v4: every number of the paper -> results/results_v4.json (+ csv). Run: python run_v4.py"""
import os, json, numpy as np, pandas as pd, numpy_financial as npf
import u1core as c, u1map as m
from u1map import P, PG, POI, e, n, COST
OUT = c.path('results'); os.makedirs(OUT, exist_ok=True)
R = {'assumptions': dict(COST, i=0.077, e=e, n=n, POI=POI)}
r_real = 1.077/1.025 - 1
SITES = {'monteria': c.monteria_pv(), 'madrid': c.madrid_pv()}
T0 = {'monteria': '2005-01-01', 'madrid': '2007-01-01'}

def yearly_multi(curves, p, k=COST):
    """curves: list (one per lifetime year) of revenue curves on PG; degradation as a smaller effective plant."""
    f = (1-k['deg'])**np.arange(len(curves))
    return np.array([np.interp(p*fi, PG, cv) for fi, cv in zip(f, curves)]).T

# ------------------------------------------------------------- A. decision map (flat indexed price)
lams = np.arange(40, 205, 5); rhos = np.array(sorted(set(np.round(np.arange(0.05, 0.1601, 0.005), 4)) | {0.077}))
for s, u in SITES.items():
    ny = len(u)//8760; Wc = m.energy_curve(u, ny); Wy = m.yearly(Wc, P); d = {}
    d['yield'] = float(u.sum()/ny); d['peak'] = float(u.max())
    raw = u.sum()/ny; clip = 1 - Wc/(raw*PG)
    d['clip_start_ilr'] = float(PG[np.argmax(clip > 0.005)]/100); d['clip_at'] = {str(x): float(100*np.interp(x*100, PG, clip)) for x in (1.5, 2, 2.5, 3)}
    dW = np.gradient(Wc, PG)*1e3/1e3              # MWh per MWdc  (= kWh/kWdc)
    d['marginal_energy_at'] = {str(x): float(np.interp(x*100, PG, dW)) for x in (1.0, 1.5, 2, 2.5, 3)}
    ILR = np.full((len(rhos), len(lams)), np.nan); LO = ILR.copy(); HI = ILR.copy()
    for a, rho in enumerate(rhos):
        for b, lam in enumerate(lams):
            p_, Nm, lo, hi, _ = m.optimum(Wy*lam, P, rho); ILR[a, b], LO[a, b], HI[a, b] = p_/100, lo/100, hi/100
    np.savez(os.path.join(OUT, f'map_{s}.npz'), lams=lams, rhos=rhos, ILR=ILR, LO=LO, HI=HI)
    cells = {}
    for lam in (43, 50, 85, 120, 175):
        for rho in (0.06, 0.077, 0.10, 0.12, 0.15):
            p_, Nm, lo, hi, N_ = m.optimum(Wy*lam, P, rho)
            if p_ == p_:
                j = int(p_-P[0]); irr = m.irr_curve(Wy[j:j+1]*lam, P[j:j+1])[0]
                cells[f'{lam}|{rho}'] = dict(ILR=p_/100, band=[lo/100, hi/100], NPV=Nm/1e6, CAPEX=float(m.capex(p_)/1e6), IRR=100*irr,
                                              clip=float(100*np.interp(p_, PG, clip)))
            else: cells[f'{lam}|{rho}'] = None; cells[f'{lam}|{rho}|best'] = dict(ILR=float(P[N_.argmax()]/100), NPV=float(N_.max()/1e6))
    d['cells'] = cells
    W1 = np.interp(P, PG, Wc); L = (m.capex(P) + m.opex(P)/c.CRFe)/(W1/c.CRF)
    d['lcoe_min'] = dict(ILR=float(P[L.argmin()]/100), LCOE=float(L.min()), indexed_breakeven=float(L.min()*c.CRFe/c.CRF))
    irr85 = m.irr_curve(Wy*85, P); k = int(np.nanargmax(irr85)); N85 = m.npv(Wy*85, P, 0.077)
    d['irrmax_85'] = dict(ILR=float(P[k]/100), IRR=float(100*irr85[k]), NPV_loss=float(100*(1-N85[k]/N85.max())))
    d['breakeven_flat_price'] = float(next(l for l in np.arange(30, 120, 0.5) if m.npv(Wy*l, P, 0.077).max() > 0))
    # normalized NPV curves for the figure
    d['curves'] = {str(lam): (m.npv(Wy*lam, P, 0.077)/m.npv(Wy*lam, P, 0.077).max()).tolist() for lam in (50, 85, 175)}
    R[s] = d

# ------------------------------------------------------------- B. price shape (duck curve)
def hist_shape(s):
    if s == 'monteria':
        dd = pd.read_csv(c.path('data', 'precio_bolsa_horario_2005_2023.csv'), parse_dates=['timestamp_local']); ts = dd.timestamp_local; p = dd.precio_cop_kwh.values
    else:
        p = c.madrid_price_hist()[:13*8760]; ts = pd.Series(pd.date_range('2007-01-01', periods=len(p), freq='h'))
    df = pd.DataFrame({'p': p, 'y': ts.dt.year.values, 'm': ts.dt.month.values, 'h': ts.dt.hour.values})
    df['rel'] = df.p/df.groupby('y').p.transform('mean')
    return df.groupby(['m', 'h']).rel.mean().unstack().values
SH = {}
for s, u in SITES.items():
    ny = len(u)//8760; ts = pd.date_range(T0[s], periods=len(u), freq='h'); M, H = ts.month.values, ts.hour.values
    sh = hist_shape(s)[M-1, H]; sh = sh/sh.mean()
    smh = pd.Series(u).groupby([M, H]).transform('mean').to_numpy().copy(); smh = smh/smh.mean()
    inj1 = np.minimum(u*100, 100); cf_of = lambda x: (inj1*x).sum()/inj1.sum()
    def duck(target, sh=sh, smh=smh, cf_of=cf_of):
        lo, hi = -3.0, 8.0
        for _ in range(60):
            kk = (lo+hi)/2; x = sh*np.exp(-kk*smh); x = x/x.mean()
            if cf_of(x) > target: lo = kk
            else: hi = kk
        return x
    cf0 = cf_of(sh); Wc = m.energy_curve(u, ny); rows = []
    targets = [cf0, 1.0, 0.9, 0.8, 0.7, 0.6]
    curves = {}
    for tgt in targets:
        x = sh if tgt == cf0 else duck(tgt); Rv = m.revenue_curve(u, x, ny); curves[round(tgt, 3)] = Rv
        for comp, scale in (('equal_average', 85.0), ('equal_capture', 85.0/tgt)):
            Ry = m.yearly(Rv*scale, P); row = dict(cf=float(tgt), comp=comp, mean_price=float(scale))
            for rho in (0.077, 0.12):
                p_, Nm, lo, hi, _ = m.optimum(Ry, P, rho); row[f'ILR_{rho}'] = (p_/100 if p_ == p_ else None); row[f'band_{rho}'] = [lo/100, hi/100]
            pp = row['ILR_0.077']
            if pp:
                j = np.searchsorted(PG, pp*100); a = np.searchsorted(PG, pp*100-20)
                row['marg_over_avg'] = float(((Rv[j]-Rv[a])/(Wc[j]-Wc[a]))/(Rv[j]/Wc[j]))
            rows.append(row)
    SH[s] = dict(sh=sh, duck=duck, curves=curves, Wc=Wc, cf0=cf0)
    R[s]['duck'] = dict(cf_hist=float(cf0), rows=rows)

# ------------------------------------------------------------- C. robust choice under price-level x duck scenarios
for s, u in SITES.items():
    ny = len(u)//8760; S = SH[s]
    shapes = {'hist': S['curves'][round(S['cf0'], 3)], '0.8': S['curves'][0.8], '0.6': S['curves'][0.6]}
    scen = [(lam, k) for lam in (60, 85, 120) for k in shapes]
    NPV = np.array([m.npv(m.yearly(shapes[k]*lam, P), P, 0.077) for lam, k in scen])/1e6
    regret = NPV.max(1, keepdims=True) - NPV
    jE, jR, jC = int(NPV.mean(0).argmax()), int(regret.max(0).argmin()), int(NPV[scen.index((85, 'hist'))].argmax())
    R[s]['robust'] = dict(scenarios=[f'{a}/{b}' for a, b in scen], scenario_ILR=[float(P[j]/100) for j in NPV.argmax(1)],
                          expected_ILR=float(P[jE]/100), minimax_ILR=float(P[jR]/100), central_ILR=float(P[jC]/100),
                          max_regret={k: float(regret[:, j].max()) for k, j in (('expected', jE), ('minimax', jR), ('central', jC))},
                          mean_NPV={k: float(NPV[:, j].mean()) for k, j in (('expected', jE), ('minimax', jR), ('central', jC))},
                          curve_mean=NPV.mean(0).tolist(), curve_maxregret=regret.max(0).tolist())

# ------------------------------------------------------------- D. back-tests (real 2024 US$, r = 5.07 %)
CPI = {2005: 4.85, 2006: 4.48, 2007: 5.69, 2008: 7.67, 2009: 2.00, 2010: 3.17, 2011: 3.73, 2012: 2.44, 2013: 1.94, 2014: 3.66,
       2015: 6.77, 2016: 5.75, 2017: 4.09, 2018: 3.18, 2019: 3.80, 2020: 1.61, 2021: 5.62, 2022: 13.12, 2023: 9.28, 2024: 5.20}
CPIes = {2007: 4.2, 2008: 1.4, 2009: 0.8, 2010: 3.0, 2011: 2.4, 2012: 2.9, 2013: 0.3, 2014: -1.0, 2015: 0.0, 2016: 1.6,
         2017: 1.1, 2018: 1.2, 2019: 0.8, 2020: -0.5, 2021: 6.5, 2022: 5.7, 2023: 3.1, 2024: 2.8}
def defl(cpi, y): return np.prod([1+cpi[k]/100 for k in range(y+1, 2025)])*np.sqrt((1+cpi[y]/100)/(1+cpi[2024]/100))
dxm = pd.read_csv(c.path('data', 'precio_bolsa_horario_2005_2023.csv'), parse_dates=['timestamp_local']); yx = dxm.timestamp_local.dt.year.values
PRICE = {'monteria': (dxm.precio_cop_kwh.values*np.array([defl(CPI, y) for y in yx])*1000/4071.0, yx, range(2005, 2024)),
         'madrid': (c.madrid_price_hist()*1000*np.repeat([defl(CPIes, y) for y in range(2007, 2024)], 8760)*1.1, np.repeat(np.arange(2007, 2024), 8760), range(2007, 2024))}
for s, u in SITES.items():
    p, yy, years = PRICE[s]; Wc = SH[s]['Wc']
    Ry, cap240, mp = [], [], []
    for y in years:
        mk = yy == y; uu, pp = u[mk], p[mk]
        Ry.append(np.array([(np.minimum(uu*x, POI)*pp).sum() for x in PG])); mp.append(pp.mean())
        e240 = np.minimum(uu*240, POI); cap240.append((e240*pp).sum()/e240.sum())
    curves = Ry + [np.mean(Ry, 0)]*(n-len(Ry))
    rev = yearly_multi(curves, P); N = m.npv(rev, P, r_real, esc=False); j = int(N.argmax())
    _, _, blo, bhi, _ = m.optimum(rev, P, r_real, esc=False)
    sweep_first = np.array([m.optimum(m.yearly(Wc*l, P), P, 0.077)[0] for l in lams])
    rows = []
    for k, y in enumerate(years):
        Nk = m.npv(m.yearly(Ry[k], P), P, r_real, esc=False); jk = int(Nk.argmax()); ok = Nk[jk] > 0
        lam_eq = (1+e)*cap240[k]; flat = float(np.interp(lam_eq, lams, sweep_first))
        rows.append(dict(year=int(y), mean_price=float(mp[k]), capture_240=float(cap240[k]), capture_factor=float(cap240[k]/mp[k]),
                         ILR=float(P[jk]/100) if ok else None, flat_ILR=flat/100, deviation_MW=float(P[jk]-flat) if ok else None))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, f'{s}_backtest.csv'), index=False)
    dev = df.deviation_MW.dropna()
    R[s]['backtest'] = dict(band=[float(blo/100), float(bhi/100)], lev_capture=float(np.mean([Ry[k][np.searchsorted(PG, P[j])] for k in range(len(Ry))])/Wc[np.searchsorted(PG, P[j])]),
                            mean_price=float(np.mean(mp)), cf_range=[float(df.capture_factor.min()), float(df.capture_factor.max())],
                            ILR=float(P[j]/100), NPV=float(N[j]/1e6), mean_dev_MW=float(dev.mean()), mad_MW=float(dev.abs().mean()),
                            max_dev_MW=float(dev.abs().max()), years_unprofitable=[int(r['year']) for r in rows if r['ILR'] is None])
    # marginal vs average capture of the block (ILR* - 0.2, ILR*) at 85 flat optimum, year by year
    pstar = R[s]['cells']['85|0.077']['ILR']*100; a_, b_ = pstar-20, pstar
    mm = []
    for k, y in enumerate(years):
        mk = yy == y; uu, pp = u[mk], p[mk]; Ea, Eb = np.minimum(uu*a_, POI), np.minimum(uu*b_, POI)
        mm.append(dict(year=int(y), capture_factor=float((Eb*pp).sum()/Eb.sum()/pp.mean()), ratio=float(((Eb-Ea)*pp).sum()/(Eb-Ea).sum()/((Eb*pp).sum()/Eb.sum()))))
    pd.DataFrame(mm).to_csv(os.path.join(OUT, f'{s}_marginal_by_year.csv'), index=False)
    R[s]['marginal_by_year'] = mm
    R[s]['corr_cf_ratio'] = float(np.corrcoef([x['capture_factor'] for x in mm], [x['ratio'] for x in mm])[0, 1])

# ------------------------------------------------------------- E. futures 2028-2047 (real 2024 US$)
yrs = np.arange(2028, 2048)
tmy = pd.read_csv(c.path('data', 'tmy_pv_monteria_local.csv')).pv_pu.values
idx = pd.date_range('2023-01-01', periods=8760, freq='h'); M8, H8 = idx.month.values, idx.hour.values
base = hist_shape('monteria')[M8-1, H8]; base = base/base.mean()
smh8 = pd.Series(tmy).groupby([M8, H8]).transform('mean').to_numpy().copy(); smh8 = smh8/smh8.mean()
inj1 = np.minimum(tmy*100, 100); cf8 = (inj1*base).sum()/inj1.sum()
def duck8(target):
    lo, hi = -3.0, 8.0
    for _ in range(60):
        kk = (lo+hi)/2; x = base*np.exp(-kk*smh8); x = x/x.mean()
        if (inj1*x).sum()/inj1.sum() > target: lo = kk
        else: hi = kk
    return x
e1 = dict(zip(range(2023, 2038), [44.7, 35.2, 30.9, 27.5, 28.6, 34.3, 40.2, 44.3, 49.7, 44.4, 43.2, 48.7, 51.2, 43.2, 46.2]))
ref = {2028: 64.62, 2029: 59.56, 2030: 62.41, 2031: 62.70, 2032: 72.81, 2033: 99.25, 2034: 118.16, 2035: 156.28, 2036: 214.63, 2037: 326.68, 2038: 584.11, 2039: 657.50}
A = {'UPME-23/37': [e1.get(y, np.mean([e1[k] for k in range(2033, 2038)])) for y in yrs], 'UPME-25/39': [min(ref.get(y, ref[2039]), 234.0) for y in yrs]}
tgt = np.interp(yrs, [2028, 2040], [cf8, 0.80]); FUT = {}
Wt = np.array([np.minimum(tmy*x, POI).sum() for x in PG])
for case, Ay in A.items():
    for dk in (False, True):
        curves = [np.array([(np.minimum(tmy*x, POI)*(Ay[k]*(duck8(tgt[k]) if dk else base))).sum() for x in PG]) for k in range(n)]
        rev = yearly_multi(curves, P); N = m.npv(rev, P, r_real, esc=False); j = int(N.argmax()); _, _, blo, bhi, _ = m.optimum(rev, P, r_real, esc=False)
        lev = float(np.mean([cv[np.searchsorted(PG, P[j])] for cv in curves])/Wt[np.searchsorted(PG, P[j])]) if N[j] > 0 else None
        FUT[case + (' + duck' if dk else '')] = dict(mean_price=float(np.mean(Ay)), ILR=float(P[j]/100) if N[j] > 0 else None, NPV=float(N[j]/1e6), lev_capture=lev, band=[float(blo/100), float(bhi/100)], best_ILR=float(P[j]/100),
                                                      flat_ILR=(float(m.optimum(m.yearly(Wt*(1+e)*lev, P), P, 0.077)[0]/100) if lev else None))
pvf = c.to_civil(c._rd(c.path('data', 'madrid', 'PpvuMadridSarah20052023_localtimefuturo_tmy.inc'))[:8760*n], yrs)
for name, f in (('SRM-27/47', 'lambda_spain_localtime_futuro_tmy.inc'), ('TYNDP-27/47', 'lambda_spain_localtime_futuro_tyndp.inc')):
    pf = np.maximum(c._rd(c.path('data', 'madrid', f))[:8760*n], 0)*1000*1.1
    curves = [np.array([(np.minimum(pvf[k*8760:(k+1)*8760]*x, POI)*pf[k*8760:(k+1)*8760]).sum() for x in PG]) for k in range(n)]
    N = m.npv(yearly_multi(curves, P), P, r_real, esc=False)
    FUT[name] = dict(ILR=None if N.max() <= 0 else float(P[N.argmax()]/100), best_NPV=float(N.max()/1e6), best_ILR=float(P[N.argmax()]/100), mean_price=float(pf.mean()),
                     zero_share=float((pf <= 0.01).mean()), pv_energy_at_zero=float(pvf[pf <= 0.01].sum()/pvf.sum()))
R['futures'] = FUT

# ------------------------------------------------------------- F. sensitivity at 85 US$/MWh, 7.7 %
SENS = {}
cases = {'base': {}, 'PV cost -25%': dict(Cpv=COST['Cpv']*0.75), 'PV cost +25%': dict(Cpv=COST['Cpv']*1.25),
         'soft costs 20%': dict(SC=1.20), 'no grid-connection cost': dict(Cgrid=0.0), 'no degradation': dict(deg=0.0),
         'inverter DC/AC limit 1.5': dict(ilr_inv=1.5), 'no inverter DC/AC limit': dict(ilr_inv=1e9)}
for s, u in SITES.items():
    Wc = SH[s]['Wc']; SENS[s] = {}
    for name, ch in list(cases.items()) + [('lifetime 25 y', 'n25'), ('lifetime 30 y', 'n30')]:
        if isinstance(ch, str):
            nn = int(ch[1:]); Wy = m.yearly(Wc, P, nn=nn); p_ = m.optimum(Wy*85, P, 0.077)[0]
        else:
            k = dict(COST, **ch); Wy = m.yearly(Wc, P, k=k); p_ = m.optimum(Wy*85, P, 0.077, k=k)[0]
        SENS[s][name] = float(p_/100)
R['sensitivity_85'] = SENS
json.dump(R, open(os.path.join(OUT, 'results_v4.json'), 'w'), indent=1, default=float)
for s in SITES:
    d = R[s]; print(s, {k: d[k] for k in ('yield', 'peak', 'clip_start_ilr', 'clip_at', 'marginal_energy_at', 'lcoe_min', 'irrmax_85', 'breakeven_flat_price')})
    pass
    for r in d['duck']['rows']: print('  duck', round(r['cf'], 3), r['comp'], r['ILR_0.077'], r['ILR_0.12'], round(r.get('marg_over_avg', np.nan), 3))
    print('  robust', {k: d['robust'][k] for k in ('scenario_ILR', 'expected_ILR', 'minimax_ILR', 'central_ILR', 'max_regret', 'mean_NPV')})
    print('  backtest', d['backtest'], ' corr', round(d['corr_cf_ratio'], 2))
print('futures', json.dumps(R['futures'], indent=0)); print('sens', json.dumps(SENS, indent=0))
