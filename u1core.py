"""U-1 v5: data loaders, calendars and time conventions.

Time conventions (checked against solar noon):
  * colA.npy (Monteria, PVGIS-ERA5, 2005-2023, real calendar with leap days) is in UTC; Colombia is UTC-5
    without DST -> shift by -5 h. XM spot prices are in local time with the same calendar.
  * Madrid PVGIS-SARAH3 series (2007-2023) and OMIE prices are stored as 8760 h/yr with 29 February removed
    (checked against the raw OMIE file). PV is in CET all year; OMIE is in civil time -> during summer time
    PV output is shifted by +1 h.
  * The stored Madrid historical prices (lambda_spain_localtime_17years.inc) are already in constant 2024 EUR
    (EUR/kWh); the OMIE 2024 file is in EUR/MWh of 2024. Negative prices are floored at zero (free curtailment).
"""
import os, re, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
def path(*p): return os.path.join(HERE, *p)

i, e, n = 0.077, 0.025, 20
def crf(rate, nn=n): return rate*(1+rate)**nn/((1+rate)**nn-1)
def esc_factor(rate, ee=e, nn=n): return ((1+ee)**np.arange(nn)/(1+rate)**np.arange(1, nn+1)).sum()
CRF = crf(i); CRFe = 1/esc_factor(i)

def _rd(f): return np.array([float(x) for x in re.findall(r't\d+\s+([-0-9.eE]+)', open(f).read().replace('\r', '\n'))])

def noleap_calendar(years):
    """Hourly timestamps of the given years with 29 February removed (8760 h per year)."""
    out = []
    for y in years:
        t = pd.date_range(f'{y}-01-01', periods=8784 if pd.Timestamp(f'{y}-12-31').dayofyear == 366 else 8760, freq='h')
        out.append(t[~((t.month == 2) & (t.day == 29))])
    return pd.DatetimeIndex(np.concatenate([x.values for x in out]))

def monteria_calendar(): return pd.date_range('2005-01-01', '2023-12-31 23:00', freq='h')
MADRID_YEARS = range(2007, 2024)
def madrid_calendar(years=MADRID_YEARS): return noleap_calendar(years)

LOSS = 0.1776          # total system losses used at both sites (14% PVGIS system losses + 3.76% inverter), as in BtM-00
LOSS_MONTERIA_RAW = 0.19   # losses with which the stored Monteria PVGIS-ERA5 series were downloaded
K_MONTERIA = (1-LOSS)/(1-LOSS_MONTERIA_RAW)   # rescales the Monteria series to the common 17.76%

MONT_PEAK = float(os.environ.get('U1_MONT_PEAK', '0') or 0)   # block B: target peak per kWdc, 0 = as downloaded
def _sharpen(u, target=None):
    """Power transform u' = a*u**g with a such that the total energy is unchanged and max(u') = target."""
    target = target or MONT_PEAK
    if not target: return u
    lo, hi = 1.0, 3.0
    for _ in range(60):
        g = (lo+hi)/2; a = u.sum()/(u**g).sum()
        if (a*u**g).max() < target: lo = g
        else: hi = g
    return a*u**g

SHIFT = float(os.environ.get('U1_SHIFT', '0') or 0)   # block B: shift of the PV series against prices, in hours (+0.5: PV later)
def _shift(u):
    """Linear interpolation of the hourly series by SHIFT hours (positive: the PV profile moves later in the day)."""
    if not SHIFT: return u
    t = np.arange(len(u)); return np.interp(t - SHIFT, t, u)

MONT_SRC = os.environ.get('U1_MONT_SRC', 'era5')   # block B: 'nsrdb' / 'nsrdb_track' use the NSRDB satellite series (fixed / single-axis tracker) for Monteria

def monteria_nsrdb_hourly(track=False):
    """NSRDB 30-min instantaneous values (UTC) -> hourly means (trapezoid over :00, :30 and the next :00), local time.
    track=True: the single-axis tracker series of prep_nsrdb.py."""
    x = np.load(path('data', 'monteria_nsrdb_track_30min.npy' if track else 'monteria_nsrdb_30min.npy')).reshape(-1, 2)
    nxt = np.roll(x[:, 0], -1)
    return np.roll(0.25*x[:, 0] + 0.5*x[:, 1] + 0.25*nxt, -5)

def monteria_pv():
    """Hourly AC output per MWdc, local time (UTC-5), 2005-2023, with 17.76% total losses."""
    if MONT_SRC == 'nsrdb': return _shift(_sharpen(monteria_nsrdb_hourly()))
    if MONT_SRC == 'nsrdb_track': return _shift(_sharpen(monteria_nsrdb_hourly(track=True)))
    u = np.load(path('data', 'colA.npy'))/120e6    # stored in W for a 120 MWdc reference array (19% losses)
    return _shift(_sharpen(np.roll(u, -5)*K_MONTERIA))

def monteria_tmy():
    """Monteria TMY per MWdc, local time, with 17.76% total losses."""
    u = pd.read_csv(path('data', 'tmy_pv_monteria_local.csv')).pv_pu.values*K_MONTERIA
    if MONT_PEAK: u = _sharpen(u, MONT_PEAK*u.max()/(np.roll(np.load(path('data', 'colA.npy'))/120e6, -5)*K_MONTERIA).max())
    return _shift(u)

def madrid_dst_mask(years):
    t = noleap_calendar(years); m = np.zeros(len(t), bool)
    for y in years:
        lsm = max(d for d in pd.date_range(f'{y}-03-25', f'{y}-03-31') if d.weekday() == 6) + pd.Timedelta(hours=2)
        lso = max(d for d in pd.date_range(f'{y}-10-25', f'{y}-10-31') if d.weekday() == 6) + pd.Timedelta(hours=2)
        m |= (t >= lsm) & (t < lso)
    return m

def to_civil(pv_cet, years):
    dst = madrid_dst_mask(years); out = pv_cet.copy(); shifted = np.r_[0.0, pv_cet[:-1]]
    out[dst] = shifted[dst]; return out

def madrid_pv():
    pv = _rd(path('data', 'madrid', 'PpvuMadridSarah20052023_localtime17years.inc'))
    return _shift(to_civil(pv, MADRID_YEARS))

def madrid_price_real():
    """OMIE day-ahead 2007-2023, constant 2024 EUR/MWh, civil time, floored at zero."""
    return np.maximum(_rd(path('data', 'madrid', 'lambda_spain_localtime_17years.inc')), 0)*1000

def madrid_price_2024():
    return np.maximum(np.loadtxt(path('data', 'madrid', 'omie_2024_spain_localtime.csv'), skiprows=1), 0)

def madrid_future(name):
    f = {'SRM-27/47': 'lambda_spain_localtime_futuro_tmy.inc', 'TYNDP-27/47': 'lambda_spain_localtime_futuro_tyndp.inc'}[name]
    return np.maximum(_rd(path('data', 'madrid', f)), 0)*1000      # constant 2024 EUR/MWh

def madrid_pv_tmy_future(nyears=20):
    return _shift(to_civil(_rd(path('data', 'madrid', 'PpvuMadridSarah20052023_localtimefuturo_tmy.inc'))[:8760*nyears], range(2028, 2028+nyears)))
