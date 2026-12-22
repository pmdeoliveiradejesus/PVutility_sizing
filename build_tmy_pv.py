"""Builds a typical meteorological year (TMY) of PV output for Monteria from the 19-year PVGIS-ERA5 hourly series
(colA.npy, 2005-2023), using the Finkelstein-Schafer statistic on daily PV energy, month by month (Sandia / ISO 15927-4 idea).
Output: tmy_pv_monteria.csv (8760 h, per-unit MW/MWdc) and the selected year for each month."""
import numpy as np, pandas as pd
u = np.load('colA.npy') / 120e6
t = pd.date_range('2005-01-01', periods=len(u), freq='h')
s = pd.Series(u, index=t)
s = s[~((s.index.month == 2) & (s.index.day == 29))]          # drop 29 Feb
daily = s.resample('D').sum().dropna(); daily = daily[~((daily.index.month == 2) & (daily.index.day == 29))]
pick = {}
for m in range(1, 13):
    dm = daily[daily.index.month == m]
    allv = np.sort(dm.values); grid = np.linspace(allv.min(), allv.max(), 200)
    F_all = np.searchsorted(allv, grid, side='right') / len(allv)
    fs = {}
    for y in range(2005, 2024):
        v = np.sort(dm[dm.index.year == y].values)
        fs[y] = np.abs(np.searchsorted(v, grid, side='right') / len(v) - F_all).mean()
    pick[m] = min(fs, key=fs.get)
tmy = pd.concat([s[(s.index.year == pick[m]) & (s.index.month == m)] for m in range(1, 13)]).values
assert len(tmy) == 8760
pd.DataFrame({'hour': np.arange(1, 8761), 'pv_pu': tmy}).to_csv('tmy_pv_monteria.csv', index=False)
print('selected years by month:', pick)
print('annual yield kWh/kWp: TMY %.1f | 19-year mean %.1f | min year %.1f | max year %.1f' % (
    tmy.sum(), s.groupby(s.index.year).sum().mean(), s.groupby(s.index.year).sum().min(), s.groupby(s.index.year).sum().max()))
print('peak pu: TMY %.3f | series %.3f' % (tmy.max(), u.max()))
