"""Monteria PV output per kWdc from NSRDB (NREL, GOES Aggregated PSM v4, 30-min, 4 km), 2005-2023.

Input : data/nsrdb/nsrdb_monteria_YYYY.csv (UTC, instantaneous 30-min values: GHI, DNI, DHI, air temperature,
        wind speed, albedo, solar zenith), downloaded with bajar_nsrdb_monteria.py.
Model : fixed tilt facing south (azimuth 180), tilt chosen to maximize the annual plane-of-array irradiation
        (as PVGIS 'optimized'); Perez transposition; ASHRAE incidence-angle modifier; Faiman module temperature
        (u0 = 26.9, u1 = 6.2, as PVGIS for c-Si); PVWatts DC model with -0.4 %/K; 17.76 % total system losses
        (14 % + 3.76 % inverter, the same as the PVGIS series of both sites). No clipping here (it is applied later).
Output: data/monteria_nsrdb_30min.npy (UTC, kW per kWdc, 2 values per hour) and the chosen tilt;
        data/monteria_nsrdb_track_30min.npy: the same plant on horizontal single-axis trackers (north-south axis,
        +-60 deg, backtracking, ground coverage ratio 0.35), same temperature, IAM and loss models (monofacial).
Needs : pvlib (pip install pvlib).
"""
import os, glob, json, numpy as np, pandas as pd, pvlib
HERE = os.path.dirname(os.path.abspath(__file__)); LAT, LON, ALT = 8.759, -75.874, 16
files = sorted(glob.glob(os.path.join(HERE, 'data', 'nsrdb', 'nsrdb_monteria_*.csv')))
df = pd.concat([pd.read_csv(f, skiprows=2) for f in files], ignore_index=True)
idx = pd.DatetimeIndex(pd.to_datetime(df[['Year', 'Month', 'Day', 'Hour', 'Minute']].rename(columns=str.lower), utc=True))
df.index = idx
sp = pvlib.solarposition.get_solarposition(idx, LAT, LON, ALT)
dni_extra = pvlib.irradiance.get_extra_radiation(idx)
def poa(tilt):
    return pvlib.irradiance.get_total_irradiance(tilt, 180, sp.apparent_zenith, sp.azimuth, df.DNI, df.GHI, df.DHI,
                                                 dni_extra=dni_extra, albedo=df['Surface Albedo'], model='perez')
tilts = np.arange(0, 21, 1); H = [poa(t).poa_global.clip(lower=0).sum() for t in tilts]; tilt = int(tilts[int(np.argmax(H))])
P = poa(tilt); aoi = pvlib.irradiance.aoi(tilt, 180, sp.apparent_zenith, sp.azimuth)
iam = pvlib.iam.ashrae(aoi)
eff = (P.poa_direct.clip(lower=0)*iam + P.poa_diffuse.clip(lower=0)).fillna(0)
tcell = pvlib.temperature.faiman(eff, df.Temperature, df['Wind Speed'], u0=26.9, u1=6.2)
pdc = pvlib.pvsystem.pvwatts_dc(eff, tcell, pdc0=1.0, gamma_pdc=-0.004)
u30 = np.clip((pdc*(1-0.1776)).fillna(0).values, 0, None)
np.save(os.path.join(HERE, 'data', 'monteria_nsrdb_30min.npy'), u30)
# single-axis tracker (round-8 review): horizontal N-S axis, +-60 deg, backtracking, GCR 0.35
tr = pvlib.tracking.singleaxis(sp.apparent_zenith, sp.azimuth, axis_tilt=0, axis_azimuth=180, max_angle=60, backtrack=True, gcr=0.35)
ttilt, tazim = tr.surface_tilt.fillna(0), tr.surface_azimuth.fillna(180)
PT = pvlib.irradiance.get_total_irradiance(ttilt, tazim, sp.apparent_zenith, sp.azimuth, df.DNI, df.GHI, df.DHI,
                                          dni_extra=dni_extra, albedo=df['Surface Albedo'], model='perez')
aoit = tr.aoi.fillna(90)
efft = (PT.poa_direct.clip(lower=0)*pvlib.iam.ashrae(aoit) + PT.poa_diffuse.clip(lower=0)).fillna(0)
tct = pvlib.temperature.faiman(efft, df.Temperature, df['Wind Speed'], u0=26.9, u1=6.2)
u30t = np.clip((pvlib.pvsystem.pvwatts_dc(efft, tct, pdc0=1.0, gamma_pdc=-0.004)*(1-0.1776)).fillna(0).values, 0, None)
np.save(os.path.join(HERE, 'data', 'monteria_nsrdb_track_30min.npy'), u30t)
print('tracker yield', round(u30t.sum()/2/len(files)), 'kWh/kWdc-yr, peak', round(u30t.max(), 3))
json.dump(dict(tilt=tilt, n=len(u30), start=str(idx[0]), end=str(idx[-1]), yield_kwh=float(u30.sum()/2/len(files)), peak=float(u30.max()),
               track_yield_kwh=float(u30t.sum()/2/len(files)), track_peak=float(u30t.max())),
          open(os.path.join(HERE, 'data', 'monteria_nsrdb_meta.json'), 'w'), indent=1)
print('tilt', tilt, 'yield', round(u30.sum()/2/len(files)), 'kWh/kWdc-yr, peak', round(u30.max(), 3), 'n', len(u30))
