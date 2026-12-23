"""U-1 v5: every number of the paper -> results/results_v5.json (+ csv, npz). Run: python run_v5.py (about 15 s)."""
import os, json, numpy as np, pandas as pd
import u1core as c, u1map as m
from u1map import P, PG, POI, e, n, COST
OUT = c.path('results'); os.makedirs(OUT, exist_ok=True)
TAG = os.environ.get('U1_TAG', '')                              # block B: suffix of the output files
COST.update(json.loads(os.environ.get('U1_COST', '{}')))        # block B: cost overrides, changed in place
R = {'assumptions': dict(COST, i=0.077, e=e, n=n, POI=POI, band_tol_capex=m.TOL, usd_per_eur=1.1, cop_per_usd=4071.0)}
I = 0.077; r_real = (1+I)/(1+e) - 1
FX = 1.1
SITES = {'monteria': c.monteria_pv(), 'madrid': c.madrid_pv()}
CAL = {'monteria': c.monteria_calendar(), 'madrid': c.madrid_calendar()}
NAMES = ('monteria', 'madrid')
def ny_of(s): return len(SITES[s])//8760
WC = {s: m.energy_curve(u, ny_of(s)) for s, u in SITES.items()}
def flat_opt(Wc, lam, rho, k=COST, nn=None, esc=True):
    return m.optimum(m.yearly(Wc*lam, P, k, nn), P, rho, k, esc)
def marg_price(Rc, Wc, p, dp=1):
    """marginal capture price: price captured by the last MWdc (block (p-dp, p], dp = 1 MW = 0.01 ILR), i.e. the
    production-weighted mean price of the unclipped hours, sum(lambda_t u_t 1[u_t p < POI]) / sum(u_t 1[u_t p < POI])"""
    a, b = np.interp(p-dp, PG, Rc), np.interp(p, PG, Rc); wa, wb = np.interp(p-dp, PG, Wc), np.interp(p, PG, Wc)
    return (b-a)/(wb-wa)
def avg_price(Rc, Wc, p): return np.interp(p, PG, Rc)/np.interp(p, PG, Wc)

# ------------------------------------------------------------------ A. decision map, collapse, bounds
lams = np.arange(40, 205, 5.0); rhos = np.array(sorted(set(np.round(np.arange(0.05, 0.1601, 0.005), 4)) | {I}))
for s in NAMES:
    u = SITES[s]; ny = ny_of(s); Wc = WC[s]; Wy = m.yearly(Wc, P); d = {}
    d['yield'] = float(u.sum()/ny); d['peak'] = float(u.max())
    clip = 1 - Wc/(u.sum()/ny*PG)
    d['clip_start_ilr'] = float(PG[np.argmax(clip > 0.005)]/100)
    d['clip_at'] = {str(x): float(100*np.interp(x*100, PG, clip)) for x in (1.5, 2, 2.5, 3)}
    wp = m.marginal_yield(Wc)
    d['marginal_yield_curve'] = dict(ilr=(PG/100).tolist(), w=wp.tolist())
    W0 = m.weighted_yield(Wc, I); d['weighted_yield_curve'] = dict(ilr=(P/100).tolist(), w=W0.tolist())
    ILR = np.full((len(rhos), len(lams)), np.nan); LO = ILR.copy(); HI = ILR.copy(); RULE = ILR.copy()
    for a, rho in enumerate(rhos):
        for b, lam in enumerate(lams):
            p_, Nm, lo, hi, _ = m.optimum(Wy*lam, P, rho); ILR[a, b], LO[a, b], HI[a, b] = p_/100, lo/100, hi/100
            RULE[a, b] = m.rule_ilr(Wc, lam, rho)
    WSTAR = np.array([[1e3*m.c_dc(rho)/lam for lam in lams] for rho in rhos])     # kWh/kWdc-yr threshold
    np.savez(os.path.join(OUT, f'map_{s}{TAG}.npz'), lams=lams, rhos=rhos, ILR=ILR, LO=LO, HI=HI, RULE=RULE, WSTAR=WSTAR)
    SINGLE = np.array([[m.rule_from_curve(W0, lam, rho) for lam in lams] for rho in rhos])
    err = np.abs(SINGLE-ILR); d['single_curve_error'] = dict(max=float(np.nanmax(err)), mean=float(np.nanmean(err)),
        max_rho_6_12=float(np.nanmax(err[(rhos >= 0.06) & (rhos <= 0.12)])))
    d['single_curve_life30'] = float(abs(m.rule_from_curve(W0, 85, I, nn=30) - flat_opt(Wc, 85, I, nn=30)[0]/100))
    ok = ~np.isnan(ILR); d['rule_vs_enum'] = dict(max_abs=float(np.nanmax(np.abs(RULE-ILR))), mean_abs=float(np.nanmean(np.abs(RULE-ILR))), cells=int(ok.sum()))
    d['upper_band_at_grid_edge'] = int(np.nansum(HI >= P[-1]/100))
    cells = {}
    for lam in (43, 50, 66.3, 85, 120, 175):
        for rho in (0.06, I, 0.10, 0.12, 0.15):
            p_, Nm, lo, hi, N_ = m.optimum(Wy*lam, P, rho)
            if p_ == p_:
                j = int(p_-P[0]); irr = m.irr_curve(Wy[j:j+1]*lam, P[j:j+1])[0]
                cells[f'{lam}|{rho}'] = dict(ILR=p_/100, band=[lo/100, hi/100], NPV=Nm/1e6, CAPEX=float(m.capex(p_)/1e6), IRR=100*irr,
                                              clip=float(100*np.interp(p_, PG, clip)), w_marg=float(np.interp(p_, PG, wp)),
                                              w_star=float(1e3*m.c_dc(rho, above_inv=p_ > COST['ilr_inv']*POI)/lam))
            else:
                cells[f'{lam}|{rho}'] = None; cells[f'{lam}|{rho}|best'] = dict(ILR=float(P[N_.argmax()]/100), NPV=float(N_.max()/1e6))
    d['cells'] = cells
    L = m.lcoe(Wy, P); j = int(L.argmin())
    d['lcoe_min'] = dict(ILR=float(P[j]/100), LCOE=float(L[j]), indexed_breakeven=float(L[j]*c.CRFe/c.CRF))
    irr85 = m.irr_curve(Wy*85, P); k = int(np.nanargmax(irr85)); N85 = m.npv(Wy*85, P, I)
    d['irrmax_85'] = dict(ILR=float(P[k]/100), IRR=float(100*irr85[k]), NPV_loss=float(100*(1-N85[k]/N85.max())),
                          IRR_at_opt=float(cells[f'85|{I}']['IRR']))
    be = {}
    for rho in (I, 0.10, 0.12, 0.15):
        lam_be = next(l for l in np.arange(30, 150, 0.5) if m.npv(Wy*l, P, rho).max() > 0)
        be[str(rho)] = dict(price=float(lam_be), ILR=float(flat_opt(Wc, lam_be, rho)[0]/100))
    d['breakeven'] = be
    # elasticities at the base point
    b0 = cells[f'85|{I}']['ILR']
    d['elasticity'] = dict(price_up10=float(flat_opt(Wc, 93.5, I)[0]/100-b0), price_dn10=float(flat_opt(Wc, 76.5, I)[0]/100-b0),
                           rate_up1=float(flat_opt(Wc, 85, I+0.01)[0]/100-b0), rate_dn1=float(flat_opt(Wc, 85, I-0.01)[0]/100-b0),
                           price_equiv_of_rate_up1=float(100*(m.c_dc(I)/m.c_dc(I+0.01)-1)),
                           price_equiv_of_rate_to12=float(100*(m.c_dc(I)/m.c_dc(0.12)-1)))
    d['curves'] = {str(lam): (m.npv(Wy*lam, P, I)/m.npv(Wy*lam, P, I).max()).tolist() for lam in (50, 85, 175)}
    R[s] = d
R['c_dc'] = {str(r): m.c_dc(r) for r in (0.05, 0.06, I, 0.10, 0.12, 0.15)}
R['w_star_base'] = 1e3*m.c_dc(I)/85

# ------------------------------------------------------------------ B. price shape (duck curve)
def hist_shape(s):
    if s == 'monteria':
        dd = pd.read_csv(c.path('data', 'precio_bolsa_horario_2005_2023.csv'), parse_dates=['timestamp_local'])
        ts = dd.timestamp_local; p = dd.precio_cop_kwh.values
    else:
        p = c.madrid_price_real(); ts = pd.Series(c.madrid_calendar())
    df = pd.DataFrame({'p': p, 'y': ts.dt.year.values, 'm': ts.dt.month.values, 'h': ts.dt.hour.values})
    df['rel'] = df.p/df.groupby('y').p.transform('mean')
    return df.groupby(['m', 'h']).rel.mean().unstack().values
SH = {}
for s in NAMES:
    u = SITES[s]; ny = ny_of(s); M, H = CAL[s].month.values, CAL[s].hour.values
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
    cf0 = cf_of(sh); Wc = WC[s]; rows = []; curves = {}
    for tgt in [cf0, 1.0, 0.9, 0.8, 0.7, 0.6]:
        x = sh if tgt == cf0 else duck(tgt); Rv = m.revenue_curve(u, x, ny); curves[round(tgt, 3)] = Rv
        for comp, scale in (('equal_average', 85.0), ('equal_capture', 85.0/tgt)):
            Ry = m.yearly(Rv*scale, P); row = dict(cf=float(tgt), comp=comp, mean_price=float(scale), flat_opt_at_mean=float(flat_opt(Wc, scale, I)[0]/100))
            for rho in (I, 0.12):
                p_, Nm, lo, hi, _ = m.optimum(Ry, P, rho); row[f'ILR_{rho}'] = (p_/100 if p_ == p_ else None); row[f'band_{rho}'] = [lo/100, hi/100]
            pp = row[f'ILR_{I}']
            if pp:
                lm = marg_price(Rv*scale, Wc, pp*100); la = avg_price(Rv*scale, Wc, pp*100)
                pa = flat_opt(Wc, la, I)[0]; Nh = m.npv(Ry, P, I); jo = int(pp*100-P[0]); ja = int(pa-P[0])
                row.update(marg_price=float(lm), avg_capture=float(la), marg_over_avg=float(lm/la),
                           map_at_avg_capture=float(pa/100), map_at_marg=float(flat_opt(Wc, lm, I)[0]/100),
                           npv_loss_capture_pct=float(100*(Nh[jo]-Nh[ja])/Nh[jo]), npv_loss_capture_pct_capex=float(100*(Nh[jo]-Nh[ja])/m.capex(pp*100)))
            rows.append(row)
    SH[s] = dict(sh=sh, duck=duck, curves=curves, cf0=cf0)
    R[s]['duck'] = dict(cf_hist=float(cf0), rows=rows)
    # hourly decomposition of the marginal block at the base optimum
    pst = R[s]['cells'][f'85|{I}']['ILR']*100; dE = np.minimum(u*pst, POI) - np.minimum(u*(pst-10), POI)
    hh = pd.Series(dE).groupby(H).sum(); R[s]['marginal_energy_by_hour'] = (hh/hh.sum()).tolist()
    R[s]['marginal_share_10_16h'] = float(hh.loc[10:15].sum()/hh.sum())

# ------------------------------------------------------------------ C. robust choice (regret against max(0, best))
for s in NAMES:
    S = SH[s]; hist = S['curves'][round(S['cf0'], 3)]
    out = {}
    sets = {'level_only': [(lam, hist) for lam in (60, 85, 120)],
            'level_x_shape_equal_average': [(lam, S['curves'][k]) for lam in (60, 85, 120) for k in (round(S['cf0'], 3), 0.8, 0.6)],
            'level_x_shape_equal_capture': [(lam*(1 if k == round(S['cf0'], 3) else S['cf0']/k), S['curves'][k]) for lam in (60, 85, 120) for k in (round(S['cf0'], 3), 0.8, 0.6)]}
    for name, sc in sets.items():
        NPV = np.array([m.npv(m.yearly(cv*lam, P), P, I) for lam, cv in sc])/1e6
        best = np.maximum(NPV.max(1, keepdims=True), 0); regret = best - NPV
        jC = int(m.npv(m.yearly(hist*85, P), P, I).argmax()); jE = int(NPV.mean(0).argmax()); jR = int(regret.max(0).argmin())
        out[name] = dict(scenario_ILR=[float(P[j]/100) if NPV[q, j] > 0 else None for q, j in enumerate(NPV.argmax(1))],
                         central_ILR=float(P[jC]/100), expected_ILR=float(P[jE]/100), minimax_ILR=float(P[jR]/100),
                         mean_NPV={k: float(NPV[:, j].mean()) for k, j in (('central', jC), ('expected', jE), ('minimax', jR))},
                         max_regret={k: float(regret[:, j].max()) for k, j in (('central', jC), ('expected', jE), ('minimax', jR))},
                         curve_mean=NPV.mean(0).tolist(), curve_maxregret=regret.max(0).tolist())
    R[s]['robust'] = out

# ------------------------------------------------------------------ D. historical prices (real 2024 US$)
CPI = {2005: 4.85, 2006: 4.48, 2007: 5.69, 2008: 7.67, 2009: 2.00, 2010: 3.17, 2011: 3.73, 2012: 2.44, 2013: 1.94, 2014: 3.66,
       2015: 6.77, 2016: 5.75, 2017: 4.09, 2018: 3.18, 2019: 3.80, 2020: 1.61, 2021: 5.62, 2022: 13.12, 2023: 9.28, 2024: 5.20}
def defl(cpi, y): return np.prod([1+cpi[k]/100 for k in range(y+1, 2025)])*np.sqrt((1+cpi[y]/100)/(1+cpi[2024]/100))
dxm = pd.read_csv(c.path('data', 'precio_bolsa_horario_2005_2023.csv'), parse_dates=['timestamp_local']); yx = dxm.timestamp_local.dt.year.values
DEDUCT = float(os.environ.get('U1_MONT_DEDUCT', '0') or 0)   # block B: US$/MWh subtracted from every Colombian spot price (floored at 0)
PRICE = {'monteria': (np.maximum(dxm.precio_cop_kwh.values*np.array([defl(CPI, y) for y in yx])*1000/R['assumptions']['cop_per_usd'] - DEDUCT, 0), yx),
         'madrid': (c.madrid_price_real()*FX, c.madrid_calendar().year.values)}
def flat_real_opt(Wc, p, k=COST): return m.optimum(m.yearly(Wc*p, P, k), P, r_real, k, esc=False)
HIST = {}
for s in NAMES:
    u = SITES[s]; p, yy = PRICE[s]; years = sorted(set(yy)); rows = []
    Rcs, Wcs = [], []
    for y in years:
        mk = yy == y; Rcs.append(m.revenue_curve(u[mk], p[mk], 1)); Wcs.append(m.energy_curve(u[mk], 1))
    if s == 'madrid':   # 2024: OMIE 2024 prices paired with each of the 17 PV years (weather-averaged)
        p24 = c.madrid_price_2024()*FX; uu = u.reshape(-1, 8760)
        Rcs.append(np.mean([m.revenue_curve(x, p24, 1) for x in uu], 0)); Wcs.append(np.mean([m.energy_curve(x, 1) for x in uu], 0)); years = years + [2024]
    pst = R[s]['cells'][f'85|{I}']['ILR']*100
    for k, y in enumerate(years):
        Rc, Wc = Rcs[k], Wcs[k]; mean_p = p[yy == y].mean() if y != 2024 else p24.mean()
        p_, Nm, lo, hi, _ = m.optimum(m.yearly(Rc, P), P, r_real, esc=False)
        cap240 = avg_price(Rc, Wc, 240)
        row = dict(year=int(y), mean_price=float(mean_p), capture_factor=float(avg_price(Rc, Wc, pst)/mean_p),
                   marg_rel_mean=float(marg_price(Rc, Wc, pst)/mean_p), marg_over_avg=float(marg_price(Rc, Wc, pst)/avg_price(Rc, Wc, pst)),
                   ILR=float(p_/100) if p_ == p_ else None)
        if p_ == p_: row['marg_over_avg_at_opt'] = float(marg_price(Rc, Wc, p_)/avg_price(Rc, Wc, p_))   # ratio at the year's own optimum
        if p_ == p_:
            row['map_capture'] = float(flat_real_opt(Wc, avg_price(Rc, Wc, p_))[0]/100)
            row['map_marginal'] = float(flat_real_opt(Wc, marg_price(Rc, Wc, p_))[0]/100)
            Nh = m.npv(m.yearly(Rc, P), P, r_real, esc=False); jo = int(p_-P[0]); ja = int(row['map_capture']*100-P[0])
            row['npv_loss_capture_pct'] = float(100*(Nh[jo]-Nh[ja])/Nh[jo])
            row['npv_loss_capture_pct_capex'] = float(100*(Nh[jo]-Nh[ja])/m.capex(p_))
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(OUT, f'{s}_history_by_year{TAG}.csv'), index=False)
    ok = df.ILR.notna(); dc = 100*(df.ILR-df.map_capture)[ok]; dm = 100*(df.ILR-df.map_marginal)[ok]
    hist_years = [k for k, y in enumerate(years) if y != 2024]
    curves = [Rcs[k] for k in hist_years]; Rmean = np.mean(curves, 0)
    p_, Nm, lo, hi, _ = m.optimum(m.yearly(Rmean, P), P, r_real, esc=False)      # whole history, mean year repeated
    R[s]['history'] = dict(years=[int(years[0]), int(years[hist_years[-1]])], mean_price=float(np.mean([p[yy == y].mean() for y in years if y != 2024])),
                           ILR=float(p_/100), band=[float(lo/100), float(hi/100)], NPV=float(Nm/1e6),
                           capture_mean=float(avg_price(Rmean, np.mean([Wcs[k] for k in hist_years], 0), p_)),
                           dev_capture=dict(bias=float(dc.mean()), mad=float(dc.abs().mean()), max=float(dc.abs().max())),
                           dev_marginal=dict(bias=float(dm.mean()), mad=float(dm.abs().mean()), max=float(dm.abs().max())),
                           unprofitable=[int(r['year']) for r in rows if r['ILR'] is None], by_year=rows,
                           npv_loss_capture_max_pct_capex=float(max(r.get('npv_loss_capture_pct_capex', 0) for r in rows)),
                           npv_loss_capture_median_pct=float(np.median([r['npv_loss_capture_pct'] for r in rows if 'npv_loss_capture_pct' in r])),
                           map_marginal_no_build=[int(r['year']) for r in rows if r['ILR'] is not None and not r['map_marginal'] == r['map_marginal']])
    if s == 'madrid':
        r24 = rows[-1]; p_, Nm, lo, hi, _ = m.optimum(m.yearly(Rcs[-1], P), P, r_real, esc=False)
        R[s]['year2024'] = dict(r24, band=[float(lo/100), float(hi/100)] if p_ == p_ else None, NPV=float(Nm/1e6))
        N24 = m.npv(m.yearly(Rcs[-1], P), P, r_real, esc=False); j13 = int(130-P[0])
        if p_ == p_:
          jo = int(p_-P[0])
          R[s]['year2024'].update(NPV_ILR1_3=float(N24[j13]/1e6), regret_ILR1_3_pct=float(100*(N24[jo]-N24[j13])/N24[jo]),
                                  regret_ILR1_3_pct_capex=float(100*(N24[jo]-N24[j13])/m.capex(p_)))
        # exchange-rate check with the ECB 2024 average
        p2, _, _, _, _ = m.optimum(m.yearly(Rmean*1.08238/FX, P), P, r_real, esc=False); R[s]['history']['ILR_fx_ECB'] = float(p2/100)
    HIST[s] = dict(years=years, Rcs=Rcs, Wcs=Wcs, mean24=float(p24.mean()) if s == 'madrid' else None)
    R[s]['corr_marg_rel_vs_cf'] = float(np.corrcoef(df.capture_factor, df.marg_rel_mean)[0, 1])

# ------------------------------------------------------------------ E. out-of-sample test (rolling 5-year window)
def realized_npv(curves_after, p_arr):
    cv = list(curves_after) + [np.mean(curves_after, 0)]*(n-len(curves_after))
    return m.npv(m.yearly_multi(cv[:n], p_arr), p_arr, r_real, esc=False)
OOS = {}
FIXED = (50, 60, 70, 85, 100, 120)
for s in NAMES:
    H_ = HIST[s]; yrs = [y for y in H_['years']]; K = 5; PR, YY = PRICE[s]
    dec = [y for y in yrs if y - K >= yrs[0] and yrs[-1] - y + 1 >= 8]
    rows = []
    Wy_full = m.yearly(WC[s], P); Llcoe = m.lcoe(Wy_full, P); ilr_lcoe = P[int(Llcoe.argmin())]
    for y in dec:
        k = yrs.index(y); past = list(range(k-K, k)); fut = list(range(k, len(yrs)))
        Rp = np.mean([H_['Rcs'][q] for q in past], 0); Wp = np.mean([H_['Wcs'][q] for q in past], 0)
        p_h = m.optimum(m.yearly(Rp, P), P, r_real, esc=False)[0]
        if not p_h == p_h: p_h = np.nan
        cap = avg_price(Rp, Wp, p_h if p_h == p_h else 200); p_f = flat_real_opt(Wp, cap)[0]
        Nreal = realized_npv([H_['Rcs'][q] for q in fut], P); jbest = int(Nreal.argmax())
        p_mean = flat_real_opt(Wp, float(np.mean([PR[YY == yrs[q]].mean() for q in past])))[0]   # flat map at the past 5-year mean price
        rule = {'past_hourly': p_h, 'past_flat_capture': p_f, 'past_mean_flat': p_mean, 'ILR_1.3': 130, 'LCOE_min': ilr_lcoe}
        # value of shape information: the future mean price is known (oracle level); the shape is taken from the past five years
        ym = lambda q: PR[YY == yrs[q]].mean() if (YY == yrs[q]).any() else (H_['mean24'] if yrs[q] == 2024 else np.nan)
        fm = float(np.nanmean([ym(q) for q in fut])); pm_ = float(np.nanmean([ym(q) for q in past]))
        pq = p_h if p_h == p_h else 200
        cf_p = avg_price(Rp, Wp, pq)/pm_; mr_p = marg_price(Rp, Wp, pq)/pm_
        for nm_, lam_ in (('oracle_mean_flat', fm), ('oracle_capture', fm*cf_p), ('oracle_marginal', fm*mr_p)):
            pz = flat_real_opt(Wp, lam_)[0]; rule[nm_] = pz if pz == pz else np.nan
        for KK in (1, 3, 'exp'):     # window sensitivity of the hourly rule
            pq = list(range(0, k)) if KK == 'exp' else list(range(k-KK, k))
            pz = m.optimum(m.yearly(np.mean([H_['Rcs'][q] for q in pq], 0), P), P, r_real, esc=False)[0]
            rule[f'past_hourly_K{KK}'] = pz if pz == pz else np.nan
        for F in FIXED:              # fixed flat prices: chosen with hindsight, for illustration only
            pz = flat_real_opt(WC[s], float(F))[0]; rule[f'fixed_{F}'] = pz if pz == pz else np.nan
        row = dict(year=int(y), expost_ILR=float(P[jbest]/100), expost_NPV=float(Nreal[jbest]/1e6))
        for nm, pp in rule.items():
            if pp == pp:
                row[nm] = dict(ILR=float(pp/100), regret=float((Nreal[jbest]-Nreal[int(pp-P[0])])/1e6),
                               regret_pct=float(100*(Nreal[jbest]-Nreal[int(pp-P[0])])/max(Nreal[jbest], 1e-9)))
            else:   # no investment: regret = best ex-post NPV (NPV of not building is 0)
                row[nm] = dict(ILR=None, regret=float(Nreal[jbest]/1e6), regret_pct=100.0)
        rows.append(row)
    summ = {}
    for nm in rows[0]:
        if nm in ('year', 'expost_ILR', 'expost_NPV'): continue
        v = [r[nm] for r in rows]; vb = [x for x in v if x['ILR'] is not None]
        summ[nm] = dict(mean_regret=float(np.mean([x['regret'] for x in v])), max_regret=float(np.max([x['regret'] for x in v])),
                        mean_regret_pct=float(np.mean([x['regret_pct'] for x in v])), n=len(v),
                        n_not_built=len(v)-len(vb),      # build decision: profitable plants not built
                        mean_regret_pct_built=float(np.mean([x['regret_pct'] for x in vb])) if vb else None,   # size decision only
                        mean_regret_pct_capex=float(np.mean([100*x['regret']*1e6/m.capex(100*r['expost_ILR']) for x, r in zip(v, rows)])))
    OOS[s] = dict(decision_years=[int(y) for y in dec], window=K, rows=rows, summary=summ)
R['out_of_sample'] = OOS

# ------------------------------------------------------------------ F. forward cases 2028-2047 (real 2024 US$)
yrs_f = np.arange(2028, 2048)
tmy = c.monteria_tmy()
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
ref = {2028: 64.62, 2029: 59.56, 2030: 62.41, 2031: 62.70, 2032: 72.81, 2033: 99.25, 2034: 118.16, 2035: 156.28, 2036: 214.63,
       2037: 326.68, 2038: 584.11, 2039: 657.50}
A = {'UPME-23/37': [e1.get(y, np.mean([e1[k] for k in range(2033, 2038)])) for y in yrs_f],
     'UPME-25/39 (stress, capped)': [min(ref.get(y, ref[2039]), 234.0) for y in yrs_f]}
tgt = np.interp(yrs_f, [2028, 2040], [cf8, 0.80]); FUT = {}
Wt = m.energy_curve(tmy, 1)
disc = (1+r_real)**-np.arange(1, n+1)
def lev_capture(curves, Wcurves, pp):
    f = (1-COST['deg'])**np.arange(n)
    Rt = np.array([np.interp(pp*fi, PG, cv) for fi, cv in zip(f, curves)]); Wt_ = np.array([np.interp(pp*fi, PG, w) for fi, w in zip(f, Wcurves)])
    return float((Rt*disc).sum()/(Wt_*disc).sum())
def lev_marginal(curves, Wcurves, pp, dp=1):
    f = (1-COST['deg'])**np.arange(n)
    dR = np.array([np.interp(pp*fi, PG, cv)-np.interp((pp-dp)*fi, PG, cv) for fi, cv in zip(f, curves)])
    dW = np.array([np.interp(pp*fi, PG, w)-np.interp((pp-dp)*fi, PG, w) for fi, w in zip(f, Wcurves)])
    return float((dR*disc).sum()/(dW*disc).sum())
for case, Ay in A.items():
    for dk in (False, True):
        curves = [m.revenue_curve(tmy, Ay[k]*(duck8(tgt[k]) if dk else base), 1) for k in range(n)]
        p_, Nm, lo, hi, N = m.optimum(m.yearly_multi(curves, P), P, r_real, esc=False)
        key = case + (' + duck curve' if dk else '')
        if p_ == p_:
            lev = lev_capture(curves, [Wt]*n, p_); lmg = lev_marginal(curves, [Wt]*n, p_)
            FUT[key] = dict(site='monteria', ILR=float(p_/100), band=[float(lo/100), float(hi/100)], NPV=float(Nm/1e6), mean_price=float(np.mean(Ay)),
                            lev_capture=lev, map_ILR=float(flat_real_opt(Wt, lev)[0]/100),
                            lev_marginal=lmg, map_marg_ILR=float(flat_real_opt(Wt, lmg)[0]/100))
        else: FUT[key] = dict(site='monteria', ILR=None, NPV=float(Nm/1e6), mean_price=float(np.mean(Ay)), best_ILR=float(P[N.argmax()]/100))
pvf = c.madrid_pv_tmy_future(n)
for name in ('SRM-27/47', 'TYNDP-27/47'):
    pf = c.madrid_future(name)[:8760*n]*FX
    curves = [m.revenue_curve(pvf[k*8760:(k+1)*8760], pf[k*8760:(k+1)*8760], 1) for k in range(n)]
    N = m.npv(m.yearly_multi(curves, P), P, r_real, esc=False)
    FUT[name + ' (stress)'] = dict(site='madrid', ILR=None if N.max() <= 0 else float(P[N.argmax()]/100), NPV=float(N.max()/1e6),
                                   mean_price=float(pf.mean()), zero_share=float((pf <= 0.01).mean()), pv_energy_at_zero=float(pvf[pf <= 0.01].sum()/pvf.sum()))
R['futures'] = FUT

# ------------------------------------------------------------------ G. sensitivity at 85 US$/MWh, 7.7 %
SENS = {}
cases = {'Base': ({}, 1.0, n), 'PV cost -25%': (dict(Cpv=COST['Cpv']*0.75), 1.0, n), 'PV cost +25%': (dict(Cpv=COST['Cpv']*1.25), 1.0, n),
         'Soft costs 20%': (dict(SC=1.20), 1.0, n), 'No grid-connection cost': (dict(Cgrid=0.0), 1.0, n), 'No degradation': (dict(deg=0.0), 1.0, n),
         'Inverter DC/AC limit 1.5': (dict(ilr_inv=1.5), 1.0, n), 'No inverter DC/AC limit': (dict(ilr_inv=1e9), 1.0, n),
         'PV cost 620 US$/kWdc (+60%)': (dict(Cpv=620.0), 1.0, n), 'DC-proportional land and civil costs +40 US$/kWdc': (dict(Cpv=COST['Cpv']+40), 1.0, n),
         'Inverter replacement in year 13': (dict(rep=1.0), 1.0, n), 'AC collection 30 US$/kW of inverter': (dict(Ccoll=30.0), 1.0, n),
         'Lifetime 25 years': ({}, 1.0, 25), 'Lifetime 30 years': ({}, 1.0, 30),
         'Yield +10%': ({}, 1.10, n), 'Yield -10%': ({}, 0.90, n),
         'Total system losses 14%': ({}, 'L14', n), 'Total system losses 19%': ({}, 'L19', n)}
for s in NAMES:
    SENS[s] = {}
    for name, (ch, ys, nn) in cases.items():
        if isinstance(ys, str): ys = (1-float(ys[1:])/100)/(1-c.LOSS)
        k = dict(COST, **ch); Wc = WC[s] if ys == 1.0 else m.energy_curve(SITES[s]*ys, ny_of(s))
        Wy = m.yearly(Wc, P, k, nn); p_ = m.optimum(Wy*85, P, I, k)[0]
        SENS[s][name] = dict(ILR=float(p_/100), rule=float(m.rule_ilr(Wc, 85, I, k, nn)) if ch.get('rep', 0) == 0 else None)
R['sensitivity_85'] = SENS

# ------------------------------------------------------------------ H. price variability (for the price-vs-rate comparison)
for s in NAMES:
    p, yy = PRICE[s]; am = pd.Series(p).groupby(yy).mean()
    R[s]['annual_mean_price'] = dict(cv=float(am.std()/am.mean()), min=float(am.min()), max=float(am.max()))

for s in NAMES:
    p, yy = PRICE[s]; am = pd.Series(p).groupby(yy).mean(); r5 = am.rolling(5).mean().dropna()
    R[s]['annual_mean_price']['rolling5'] = dict(min=float(r5.min()), max=float(r5.max()), cv=float(r5.std()/r5.mean()))
dd = pd.read_csv(c.path('data', 'precio_bolsa_horario_2005_2023.csv'), parse_dates=['timestamp_local'])
dd['rel'] = dd.precio_cop_kwh/dd.groupby(dd.timestamp_local.dt.year).precio_cop_kwh.transform('mean')
R['monteria']['hourly_price_profile'] = dd.groupby('hora').rel.mean().tolist()
za, zb = np.load(os.path.join(OUT, f'map_monteria{TAG}.npz')), np.load(os.path.join(OUT, f'map_madrid{TAG}.npz')); gap = za['ILR']-zb['ILR']
R['site_gap'] = dict(min=float(np.nanmin(gap)), max=float(np.nanmax(gap)), at85=float(R['monteria']['cells'][f'85|{I}']['ILR']-R['madrid']['cells'][f'85|{I}']['ILR']),
                     history=float(R['monteria']['history']['ILR']-R['madrid']['history']['ILR']))
# ------------------------------------------------------------------ J. shape break: decide with the past shape, evaluate under a deepening duck curve
if not TAG:
    SB = {}
    for s in NAMES:
        tg = sorted(SH[s]['curves'].keys()); cv = SH[s]['curves']; Wc = WC[s]; cf0 = SH[s]['cf0']
        def curve_at(t):     # linear interpolation of the unit-price revenue curve in the ILR-1 capture factor
            t = min(max(t, tg[0]), tg[-1]); j = max(i for i, x in enumerate(tg) if x <= t)
            if j == len(tg)-1: return cv[tg[j]]
            a = (t-tg[j])/(tg[j+1]-tg[j]); return (1-a)*cv[tg[j]] + a*cv[tg[j+1]]
        base = cv[min(tg, key=lambda x: abs(x-cf0))]
        p_hist = m.optimum(m.yearly(base*85, P), P, I)[0]
        out = {}
        for end in (0.8, 0.6):
            path = np.linspace(cf0, end, n); curves = [curve_at(t)*85 for t in path]
            N = m.npv(m.yearly_multi(curves, P), P, I); jb = int(N.argmax())
            rules = {'no_shape (flat map at the mean price)': flat_opt(Wc, 85, I)[0],
                     'past shape, hourly optimum': p_hist,
                     'past shape, flat map at the plant capture price': flat_opt(Wc, 85*avg_price(base, Wc, p_hist), I)[0],
                     'past shape, flat map at the marginal capture price': flat_opt(Wc, 85*marg_price(base, Wc, p_hist), I)[0],
                     'path-average shape, hourly optimum': m.optimum(m.yearly(np.mean(curves, 0), P), P, I)[0]}
            out[str(end)] = dict(true_ILR=float(P[jb]/100), true_NPV=float(N[jb]/1e6),
                                 rules={k: dict(ILR=float(v/100), regret_pct=float(100*(N[jb]-N[int(v-P[0])])/N[jb])) for k, v in rules.items()})
        SB[s] = out
    R['shape_break'] = SB
# ------------------------------------------------------------------ L. regret of fixed ratios: ILR 1.3 and 1.43 (DC/AC 1.3 with inverters at 1.1 x POI)
FIX = {}
for s in NAMES:
    Wy = m.yearly(WC[s], P); N85 = m.npv(Wy*85, P, I); jo = int(np.nanargmax(N85))
    FIX[s] = {'85': {str(x): dict(pct=float(100*(N85[jo]-N85[int(round(x*100))-P[0]])/N85[jo]), pct_capex=float(100*(N85[jo]-N85[int(round(x*100))-P[0]])/m.capex(P[jo]))) for x in (1.3, 1.43)}}
    if s == 'madrid':
        Rc = HIST['madrid']['Rcs'][-1]; N24 = m.npv(m.yearly(Rc, P), P, r_real, esc=False); j4 = int(np.nanargmax(N24))
        FIX[s]['2024'] = {str(x): dict(pct=float(100*(N24[j4]-N24[int(round(x*100))-P[0]])/N24[j4]), pct_capex=float(100*(N24[j4]-N24[int(round(x*100))-P[0]])/m.capex(P[j4]))) for x in (1.3, 1.43)}
R['fixed_ratio_regret'] = FIX
# ------------------------------------------------------------------ K. weather pairing of the Spanish ratio (marginal / plant capture price)
if not TAG:
    u = SITES['madrid']; uu = u.reshape(-1, 8760); p, yy = PRICE['madrid']; pst = R['madrid']['cells'][f'85|{I}']['ILR']*100
    def ratio(ux, px): Rc, Wc_ = m.revenue_curve(ux, px, 1), m.energy_curve(ux, 1); return float(marg_price(Rc, Wc_, pst)/avg_price(Rc, Wc_, pst))
    p23 = p[yy == 2023]; r23 = [ratio(x, p23) for x in uu]; p24 = c.madrid_price_2024()*FX; r24 = [ratio(x, p24) for x in uu]
    R['weather_pairing'] = dict(ilr=float(pst/100), ratio_2023_matched=r23[-1], ratio_2023_mismatched_mean=float(np.mean(r23[:-1])),
                                ratio_2024_by_pv_year=dict(min=float(min(r24)), max=float(max(r24)), mean=float(np.mean(r24))))
# ------------------------------------------------------------------ I. Monteria with NSRDB satellite data (hourly and 30-min)
fn = c.path('data', 'monteria_nsrdb_30min.npy')
if os.path.exists(fn) and not TAG:
    u30 = np.load(fn); un = c.monteria_nsrdb_hourly(); ue = SITES['monteria']; nyn = len(un)//8760
    out = {}
    for nm_, W_ in (('era5_hourly', WC['monteria']), ('nsrdb_hourly', m.energy_curve(un, nyn)), ('nsrdb_30min', m.energy_curve(u30, nyn)/2)):
        row = {}
        for lam in (43, 60, 85, 120, 175):
            p_, Nm, lo, hi, _ = m.optimum(m.yearly(W_*lam, P), P, I)
            row[str(lam)] = None if p_ != p_ else dict(ILR=float(p_/100), band=[float(lo/100), float(hi/100)])
        out[nm_] = row
    meta = json.load(open(c.path('data', 'monteria_nsrdb_meta.json')))
    D = un[:len(un)//24*24].reshape(-1, 24)
    out['stats'] = dict(tilt=meta['tilt'], yield_nsrdb=float(un.sum()/nyn), yield_era5=float(ue.sum()/(len(ue)//8760)),
                        peak_nsrdb_hourly=float(un.max()), peak_nsrdb_30min=float(u30.max()), peak_era5=float(ue.max()),
                        p99_nsrdb=float(np.quantile(un[un > 0], .99)), p99_era5=float(np.quantile(ue[ue > 0], .99)),
                        corr_hourly=float(np.corrcoef(un, ue)[0, 1]),
                        clip_start_nsrdb=float(next(x for x in np.arange(1, 6, .01) if np.minimum(un*x, 1).sum() < .995*un.sum()*x)))
    R['nsrdb_check'] = out
json.dump(R, open(os.path.join(OUT, f'results_v5{TAG}.json'), 'w'), indent=1, default=float)
for s in NAMES:
    d = R[s]; print('\n==', s, {k: d[k] for k in ('yield', 'peak', 'clip_start_ilr', 'lcoe_min', 'irrmax_85', 'breakeven', 'elasticity', 'rule_vs_enum', 'upper_band_at_grid_edge', 'annual_mean_price', 'marginal_share_10_16h')})
    for k, v in d['cells'].items():
        if v and '|' in k: print('  ', k, {a: (round(b, 2) if isinstance(b, float) else [round(x, 2) for x in b] if isinstance(b, list) else b) for a, b in v.items()})
    for r in d['duck']['rows']: print('  duck', round(r['cf'], 3), r['comp'], r[f'ILR_{I}'], r['ILR_0.12'], {k: round(r[k], 3) for k in ('marg_over_avg', 'map_at_avg_capture', 'map_at_marg') if k in r})
    for k, v in d['robust'].items(): print('  robust', k, {a: v[a] for a in ('scenario_ILR', 'central_ILR', 'expected_ILR', 'minimax_ILR', 'max_regret', 'mean_NPV')})
    h = d['history']; print('  history', {k: h[k] for k in h if k != 'by_year'})
    print('  corr', round(d['corr_marg_rel_vs_cf'], 2))
    if s == 'madrid': print('  2024', d['year2024'])
    print('  OOS', json.dumps(R['out_of_sample'][s]['summary']))
print('futures', json.dumps(R['futures'], indent=0)); print('sens', json.dumps(SENS, indent=0)); print('c_dc', R['c_dc'], R['w_star_base'])
