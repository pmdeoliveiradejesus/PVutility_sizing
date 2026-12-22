"""U-1 v4: decision map of the NPV-optimal ILR. Uses u1core.py (data loaders and time conventions).
Cost assumptions follow the Ember benchmark as cited (soft costs 10 %, grid connection 76 US$/kW of POI,
PV degradation 0.5 %/yr). Inverters: AC capacity = max(POI, P_dc / ILR_inv_max) so that the DC/AC ratio of each
inverter never exceeds ILR_inv_max (export limited to the POI by the plant controller)."""
import numpy as np, pandas as pd
import u1core as c
POI, e, n = 100.0, 0.025, 20
COST = dict(Cpv=388.0, Cinv=48.0, Cgrid=76.0, SC=1.10, OM=12.5, deg=0.005, ilr_inv=2.0)
PG = np.arange(50, 701)                       # fine DC grid for interpolation (MWdc)
P = np.arange(100, 451)                       # decision grid

def capex(p, k=COST):
    inv = np.maximum(POI, np.asarray(p, float)/k['ilr_inv'])
    return (k['Cpv']*p + k['Cinv']*inv + k['Cgrid']*POI)*1e3*k['SC']
def opex(p, k=COST): return k['OM']*np.asarray(p, float)*1e3

def energy_curve(u, ny):
    """Mean annual injected energy W(P) on the fine grid."""
    return np.array([np.minimum(u*x, POI).sum()/ny for x in PG])
def revenue_curve(u, price, ny):
    """Mean annual revenue R(P) on the fine grid for an hourly price aligned with u."""
    return np.array([(np.minimum(u*x, POI)*price).sum()/ny for x in PG])

def yearly(curve, p, k=COST, nn=None):
    """curve(P*(1-d)^(t-1)) for t = 1..n  -> array sizes x years (degradation = smaller effective plant)."""
    f = (1-k['deg'])**np.arange(nn or n)
    return np.array([np.interp(p*fi, PG, curve) for fi in f]).T

def npv(rev_y, p, rho, k=COST, esc=True):
    """rev_y: sizes x years revenue in first-year money (escalated at e if esc) ; rho nominal if esc else real."""
    nn = rev_y.shape[1]; t = np.arange(nn); g = (1+e)**t if esc else np.ones(nn)
    cf = (rev_y - opex(p, k)[:, None])*g
    return cf @ (1+rho)**-np.arange(1, nn+1) - capex(p, k)

def optimum(rev_y, p, rho, k=COST, esc=True, tol=0.01):
    N = npv(rev_y, p, rho, k, esc); j = int(N.argmax())
    band = p[N >= (1-tol)*N[j]] if N[j] > 0 else np.array([np.nan])
    return (p[j] if N[j] > 0 else np.nan), N[j], band.min(), band.max(), N

def irr_curve(rev_y, p, k=COST, esc=True):
    import numpy_financial as npf
    nn = rev_y.shape[1]; t = np.arange(nn); g = (1+e)**t if esc else np.ones(nn)
    return np.array([npf.irr(np.r_[-capex(p[j], k), (rev_y[j]-opex(p[j], k))*g]) for j in range(len(p))])
