"""Common core of paper U-1 (v3): data in local civil time, costs, economics and the two sizing rules.

Time conventions (checked, see README):
  * colA.npy (Monteria, PVGIS-ERA5) is in UTC; Colombia is UTC-5 without DST  -> shift by -5 h.
  * Madrid PVGIS-SARAH3 series are in CET (UTC+1) all year; OMIE prices are in civil time (CET/CEST)
    -> during summer time (last Sunday of March to last Sunday of October) PV is shifted by +1 h.
Economics (nominal, price indexed at e from a first-year value lam):
  NPV(P; rate) = (W*lam - OPEX) * sum_t (1+e)^(t-1)/(1+rate)^t - CAPEX
  1st best = argmax NPV(P; i)      (i = 7.7 %, cost of capital of the project)
  2nd best = argmax NPV(P; h)      (h > i, hurdle rate the investor requires on the marginal MW;
                                    equivalently the largest P whose last MW still earns an IRR of h)
Real-terms analyses (historical and future, constant 2024 US$) use r = (1+i)/(1+e)-1 and r_h = (1+h)/(1+e)-1.
A constant real price p is equivalent to an indexed first-year price lam = (1+e)*p.
LCOE as in BtM-00: (CAPEX + OPEX/CRF_e)/(W/CRF)."""
import os, re, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def path(*p): return os.path.join(HERE, *p)

POI, i, e, n = 100.0, 0.077, 0.025, 20
Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5
H_BASE = 0.12                                  # base hurdle rate on the marginal MW (nominal)
P = np.arange(100, 451)                        # MWdc grid, ILR 1.00-4.50

def crf(rate, nn=n): return rate*(1+rate)**nn/((1+rate)**nn-1)
def esc_factor(rate, ee=e, nn=n): return ((1+ee)**np.arange(nn)/(1+rate)**np.arange(1, nn+1)).sum()
CRF = crf(i); CRFe = 1/esc_factor(i)

def capex(p): return (Cpv*p + Cinv*POI)*1e3*SC
def opex(p): return OM*p*1e3

def _rd(f): return np.array([float(x) for x in re.findall(r't\d+\s+([-0-9.eE]+)', open(f).read().replace('\r', '\n'))])

def monteria_pv():
    """Hourly AC output per MWdc, local time (UTC-5), 2005-2023 (166 536 h)."""
    u = np.load(path('data', 'colA.npy'))/120e6
    return np.roll(u, -5)          # local hour t = UTC hour t+5; the 5 wrapped hours are night

def madrid_dst_mask(years, hours_per_year=8760):
    m = []
    for y in years:
        t = pd.date_range(f'{y}-01-01', periods=hours_per_year, freq='h')
        lsm = max(d for d in pd.date_range(f'{y}-03-25', f'{y}-03-31') if d.weekday() == 6) + pd.Timedelta(hours=2)
        lso = max(d for d in pd.date_range(f'{y}-10-25', f'{y}-10-31') if d.weekday() == 6) + pd.Timedelta(hours=3)
        m.append((t >= lsm) & (t < lso))
    return np.concatenate(m)

def to_civil(pv_cet, years):
    """Shift a CET PV series to Spanish civil time: during summer time output appears 1 h later."""
    dst = madrid_dst_mask(years)
    out = pv_cet.copy(); shifted = np.r_[0.0, pv_cet[:-1]]
    out[dst] = shifted[dst]
    return out

def madrid_pv():
    pv = _rd(path('data', 'madrid', 'PpvuMadridSarah20052023_localtime17years.inc'))
    return to_civil(pv, range(2007, 2024))

def madrid_price_hist():   # EUR/kWh nominal, civil time
    return np.maximum(_rd(path('data', 'madrid', 'lambda_spain_localtime_17years.inc')), 0)

def injected(u, p, ny):    # mean annual injected energy (MWh) for each size in p
    return np.array([np.minimum(u*x, POI).sum()/ny for x in np.atleast_1d(p)])

def flat_npv(W, lam, rate, pp=P):
    return (W*lam - opex(pp))*esc_factor(rate) - capex(pp)

def lcoe(W, pp=P):
    return (capex(pp) + opex(pp)/CRFe)/(W/CRF)

def irr_esc(c, cf1):
    import numpy_financial as npf
    return npf.irr(np.r_[-c, cf1*(1+e)**np.arange(n)])

def dpbt(c, cf1, rate=i):
    cum = np.cumsum((1+e)**np.arange(n)/(1+rate)**np.arange(1, n+1))*cf1
    if cf1 <= 0 or cum[-1] < c: return np.nan
    k = int(np.argmax(cum >= c)); prev = cum[k-1] if k else 0.0
    return k + (c-prev)/(cum[k]-prev)

def rules_flat(W, lam, h=H_BASE, pp=P):
    """1st best (max NPV at i) and 2nd best (max NPV at h), both reported with NPV at i."""
    N = flat_npv(W, lam, i, pp); Nh = flat_npv(W, lam, h, pp)
    k1 = int(N.argmax()); k2 = int(Nh.argmax()) if Nh.max() > 0 else None
    return k1, k2, N

def design_row(W, Wraw, lam, k, pp=P):
    c, cf1 = capex(pp[k]), W[k]*lam - opex(pp[k])
    return dict(P=int(pp[k]), ILR=pp[k]/POI, CAPEX=c/1e6, NPV=flat_npv(W[k:k+1], lam, i, pp[k:k+1])[0]/1e6,
                IRR=100*irr_esc(c, cf1), DPBT=dpbt(c, cf1), clip=100*(1-W[k]/Wraw[k]), LCOE=lcoe(W[k:k+1], pp[k:k+1])[0],
                W=W[k]/1e3)
