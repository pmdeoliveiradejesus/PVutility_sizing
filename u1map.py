"""U-1 v5: cost model, NPV, optimum, near-optimal band, LCOE and the marginal-yield rule.

Cost assumptions (Ember benchmark): PV 388 US$/kWdc, inverter 48 US$/kW, grid connection 76 US$/kW of POI,
soft costs 10 %, O&M 12.5 US$/kWdc-yr, degradation 0.5 %/yr (a smaller effective plant).
Inverters: AC capacity = max(POI, Pdc / ilr_inv) so that the DC/AC ratio of each inverter never exceeds ilr_inv;
export is limited to the POI. Optional (sensitivity): inverter replacement in year t_rep at a share of the
initial inverter cost, and an AC-collection cost per kW of inverter capacity.
All costs are linear in capacity, so NPV(ILR, POI) = POI * NPV(ILR, 1): results are per 100 MW of POI.
"""
import os, numpy as np
POI, e, n = 100.0, 0.025, 20
# Optional sensitivity (block B): stylized sub-hourly variability inside each hour, U1_SUBHOURLY = kappa.
# Each hourly value u is split into 12 five-minute values u*(1 + kappa*v(x)*z_k), x = u/max(u), v(x) = 4x(1-x)
# (largest variability at intermediate output, none at night or at the clear-sky peak), z_k a fixed standardized
# pattern; kappa is reduced hour by hour so that the values stay within [0, max(u)]. kappa = 0: hourly model.
SUB = float(os.environ.get('U1_SUBHOURLY', '0') or 0)
_Z = np.sort(np.random.default_rng(12345).standard_normal(12)); _Z = (_Z-_Z.mean())/_Z.std()
def _expand(u):
    # the dispersion of each hour is limited so that no five-minute value exceeds the peak of the hourly series
    # or falls below zero; the hourly mean is preserved exactly because the pattern _Z has zero mean.
    u = np.asarray(u, float); um = max(u.max(), 1e-12); x = u/um; v = 4*x*(1-x)
    k = np.full(u.shape, SUB)
    with np.errstate(divide='ignore', invalid='ignore'):
        k = np.minimum(k, np.where(v > 0, (um/np.maximum(u, 1e-12) - 1)/(v*_Z.max()), SUB))
        k = np.minimum(k, np.where(v > 0, 1/(v*(-_Z.min())), SUB))
    return u[:, None]*(1 + (k*v)[:, None]*_Z[None, :])
COST = dict(Cpv=388.0, Cinv=48.0, Cgrid=76.0, SC=1.10, OM=12.5, deg=0.005, ilr_inv=2.0, Ccoll=0.0, rep=0.0, t_rep=13)
PG = np.arange(50, 901)                       # fine DC grid for interpolation (MWdc)
P = np.arange(100, 601)                       # decision grid: ILR 1.00-6.00
TOL = 0.01                                    # band tolerance: 1 % of the CAPEX of the optimum

def inv_cap(p, k=COST): return np.maximum(POI, np.asarray(p, float)/k['ilr_inv'])
def capex(p, k=COST):
    p = np.asarray(p, float)
    return (k['Cpv']*p + (k['Cinv'] + k['Ccoll'])*inv_cap(p, k) + k['Cgrid']*POI)*1e3*k['SC']
def opex(p, k=COST): return k['OM']*np.asarray(p, float)*1e3

CLIPCORR = float(os.environ.get('U1_CLIPCORR', '0') or 0)   # block B: extra (sub-hourly) clipping loss, share of the energy at ILR 2.0
def _corr(u, curve):
    # loss growing linearly from the start of clipping (ILR 1/peak) to CLIPCORR at ILR 2.0 and beyond (stress test of the
    # hourly bias; magnitude after Prilliman et al. 2024: sub-hourly corrections change annual energy by up to ~3 % at ILR 2)
    if CLIPCORR <= 0: return curve
    i0 = 1/max(np.asarray(u, float).max(), 1e-12); ilr = PG/POI
    return curve*(1 - CLIPCORR*np.clip((ilr - i0)/(2 - i0), 0, 5/3))   # capped at 5/3 x CLIPCORR (5 % for 3 %)
def energy_curve(u, ny):
    return _corr(u, _energy_curve(u, ny))
def revenue_curve(u, price, ny):
    return _corr(u, _revenue_curve(u, price, ny))
def _energy_curve(u, ny):
    if SUB > 0:
        us = _expand(u); return np.array([np.minimum(us*x, POI).sum()/(12*ny) for x in PG])
    return np.array([np.minimum(u*x, POI).sum()/ny for x in PG])
def _revenue_curve(u, price, ny):
    if SUB > 0:
        us = _expand(u); pr = np.asarray(price, float)[:, None]
        return np.array([(np.minimum(us*x, POI)*pr).sum()/(12*ny) for x in PG])
    return np.array([(np.minimum(u*x, POI)*price).sum()/ny for x in PG])

def yearly(curve, p, k=COST, nn=None):
    """curve(P*(1-d)^(t-1)), t = 1..n -> sizes x years."""
    f = (1-k['deg'])**np.arange(nn or n)
    return np.array([np.interp(p*fi, PG, curve) for fi in f]).T
def yearly_multi(curves, p, k=COST):
    f = (1-k['deg'])**np.arange(len(curves))
    return np.array([np.interp(p*fi, PG, cv) for fi, cv in zip(f, curves)]).T

def npv(rev_y, p, rho, k=COST, esc=True):
    """rev_y: sizes x years (first-year money, escalated at e if esc). rho nominal if esc, real otherwise."""
    nn = rev_y.shape[1]; t = np.arange(nn); g = (1+e)**t if esc else np.ones(nn)
    cf = (rev_y - opex(p, k)[:, None])*g
    if k['rep'] > 0 and k['t_rep'] <= nn:                         # inverter replacement (same real cost share)
        cf[:, k['t_rep']-1] -= k['rep']*k['Cinv']*inv_cap(p, k)*1e3*k['SC']*g[k['t_rep']-1]
    return cf @ (1+rho)**-np.arange(1, nn+1) - capex(p, k)

def optimum(rev_y, p, rho, k=COST, esc=True, tol=TOL):
    """(P*, NPVmax, band_lo, band_hi, NPV curve). Band: NPV >= NPVmax - tol*CAPEX(P*)."""
    N = npv(rev_y, p, rho, k, esc); j = int(N.argmax())
    if N[j] <= 0: return np.nan, N[j], np.nan, np.nan, N
    band = p[N >= N[j] - tol*capex(p[j], k)]
    return p[j], N[j], band.min(), band.max(), N

def irr_curve(rev_y, p, k=COST, esc=True):
    import numpy_financial as npf
    nn = rev_y.shape[1]; t = np.arange(nn); g = (1+e)**t if esc else np.ones(nn)
    return np.array([npf.irr(np.r_[-capex(p[j], k), (rev_y[j]-opex(p[j], k))*g]) for j in range(len(p))])

def lcoe(Wy, p, i=0.077, k=COST):
    """Asset LCOE (constant price, BtM-00 definition) with degraded energy: (CAPEX + OPEX/CRFe) / sum_t W_t/(1+i)^t.
    Without degradation the denominator is W/CRF."""
    nn = Wy.shape[1]; crfe = 1/(((1+e)**np.arange(nn))/(1+i)**np.arange(1, nn+1)).sum()
    return (capex(p, k) + opex(p, k)/crfe)/(Wy @ (1+i)**-np.arange(1, nn+1))

def annuity_esc(rho, nn=n): return (((1+e)**np.arange(nn))/(1+rho)**np.arange(1, nn+1)).sum()

def c_dc(rho, k=COST, nn=n, above_inv=False):
    """Annualized (escalating first-year) cost of one kWdc, US$/kWdc-yr: SC*Cpv/A(rho) + OM
    (+ the inverter and collection cost per kWdc when the plant is above the inverter limit)."""
    cap = k['Cpv'] + ((k['Cinv'] + k['Ccoll'])/k['ilr_inv'] if above_inv else 0.0)
    return k['SC']*cap/annuity_esc(rho, nn) + k['OM']

def marginal_yield(Wc):
    """dW/dP on the fine grid: MWh per MWdc-yr = kWh per kWdc-yr."""
    return np.gradient(Wc, PG)

def weighted_yield(Wc, rho, k=COST, nn=n):
    """w_rho(P) on the decision grid P: marginal yield weighted by degradation and discounting (kWh/kWdc-yr)."""
    t = np.arange(nn); g = ((1+e)**t)/(1+rho)**(t+1); f = (1-k['deg'])**t
    wp = marginal_yield(Wc)
    return np.array([(g*f*np.interp(x*f, PG, wp)).sum() for x in P])/g.sum()

def rule_from_curve(weff, lam, rho, k=COST, nn=n):
    """ILR from a given weighted curve weff (on P) and the kinked annualized cost at rho."""
    cost = np.where(P > k['ilr_inv']*POI, c_dc(rho, k, nn, True), c_dc(rho, k, nn, False))
    ok = weff*lam/1e3 >= cost
    return P[np.where(ok)[0].max()]/POI if ok.any() else np.nan

def rule_ilr(Wc, lam, rho, k=COST, nn=n):
    """ILR from the marginal-yield rule: largest P with  w_eff(P) * lam >= c_dc, where w_eff is the degradation-
    and discount-weighted marginal yield. lam: first-year price (indexed at e)."""
    t = np.arange(nn); g = ((1+e)**t)/(1+rho)**(t+1); f = (1-k['deg'])**t
    wp = marginal_yield(Wc)
    weff = np.array([(g*f*np.interp(x*f, PG, wp)).sum() for x in P])/g.sum()
    cost = np.where(P > k['ilr_inv']*POI, c_dc(rho, k, nn, True), c_dc(rho, k, nn, False))
    ok = weff*lam/1e3 >= cost                      # (kWh/kWdc-yr)*(US$/MWh)/1000 = US$/kWdc-yr
    return P[np.where(ok)[0].max()]/POI if ok.any() else np.nan
