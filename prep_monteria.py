"""Rebuild the Monteria PVGIS-ERA5 input (data/colA.npy) from the raw series and check it.

Raw input: data/raw/monteria/pvgis_era5_monteria_8.759_-75.874_120MWp_19pct_2005_2023.csv,
the hourly PVGIS-ERA5 output of a 120 MWp array at 8.759 N, 75.874 W (19 % system losses,
2005-2023, UTC), exported verbatim from column A of the author's original spreadsheet model
(PVsizing.xlsx, sheet Asses1), where the PVGIS download was pasted. u1core.py converts it to
local time (UTC-5) and to the 17.76 % losses used for both sites.

Usage:  python prep_monteria.py            (check)
        python prep_monteria.py --write    (rebuild data/colA.npy)
"""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, 'data', 'raw', 'monteria', 'pvgis_era5_monteria_8.759_-75.874_120MWp_19pct_2005_2023.csv')
d = pd.read_csv(RAW, comment='#')
x = d['P_W'].to_numpy(float)
assert len(x) == 166536 and d['time'].iloc[0] == '20050101:0030', 'unexpected raw series'
f = os.path.join(HERE, 'data', 'colA.npy')
if '--write' in sys.argv:
    np.save(f, x); print('data/colA.npy written from the raw series')
same = np.array_equal(np.load(f), x)
print(f'Monteria PVGIS-ERA5: {len(x)} hours, yield {x.sum()/19/120e6:.1f} kWh/kWp per year (19 % losses), '
      + ('identical to data/colA.npy' if same else 'DIFFERENT from data/colA.npy'))
