"""Rebuild the Madrid input series from the raw downloads and check them against data/madrid/.

Raw inputs (data/raw/madrid/):
  2005_2023_database.xlsx, sheet PVoutput : PVGIS-SARAH3 hourly output of 1 kWp in Madrid
      (40.417 N, 3.703 W, 665 m; slope 37 deg, azimuth -4 deg; 14 % system losses in PVGIS
      plus 3.76 % inverter losses), 2005-2023, timestamps in UTC (series of BtM-00,
      De Oliveira-De Jesus et al., J. Energy Storage 180 (2026) 124014).
  omie_spot_espana_2005_2023_raw.csv : OMIE day-ahead marginal prices, Spain, nominal EUR/MWh,
      periods 1..24 (23/25) in Spanish civil time; downloaded with omie_descarga.py (OMIE
      marginalpdbc files) and, for 2014-2017, the e-sios indicator 600 (esios_descarga.py;
      the e-sios token is personal: esios_token.txt or the ESIOS_TOKEN variable, never in
      the code or the repository).
  esios805.csv : e-sios indicator 805 (Spanish day-ahead price) for 2014-2017, an independent
      check of the raw prices (validar_805.py).

construir_entradas_multianual.py (the script of BtM-00/BtM-01) converts the series to civil
time, removes 29 February, deflates the prices with the INE CPI (base 2025) to 2024 euros and
writes the GAMS include files. This script runs it for 2007-2023 in a temporary folder and
compares the two series used here (prices and PV) with data/madrid/; with --write it copies
them there. Negative prices are floored at zero later, in u1core.py.

Usage:  python prep_madrid.py            (check)
        python prep_madrid.py --write    (rebuild data/madrid/ from the raw files)
"""
import os, re, sys, shutil, subprocess, tempfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.path.join(HERE, 'data', 'raw', 'madrid'); OUT = os.path.join(HERE, 'data', 'madrid')
FILES = ('lambda_spain_localtime_17years.inc', 'PpvuMadridSarah20052023_localtime17years.inc')

def rd(p): return np.array([float(x) for x in re.findall(r't\d+\s+([0-9.eE+-]+)', open(p).read())])

# independent check of the raw prices against e-sios indicator 805 (2014-2017)
k = ['ano', 'mes', 'dia', 'periodo']
o = pd.read_csv(os.path.join(RAW, 'omie_spot_espana_2005_2023_raw.csv')).drop_duplicates(k)
e = pd.read_csv(os.path.join(RAW, 'esios805.csv'))
m = o.merge(e, on=k, suffixes=('_omie', '_805'))
print(f'raw prices vs e-sios 805: {len(m)} common hours, max abs difference {(m.precio_ES_omie - m.precio_ES_805).abs().max():.3f} EUR/MWh')

with tempfile.TemporaryDirectory() as tmp:
    for f in ('construir_entradas_multianual.py', 'omie_spot_espana_2005_2023_raw.csv', '2005_2023_database.xlsx'):
        shutil.copy(os.path.join(RAW, f), tmp)
    subprocess.run([sys.executable, 'construir_entradas_multianual.py', '17years'], cwd=tmp, check=True, stdout=subprocess.DEVNULL)
    ok = True
    for f in FILES:
        a, b = rd(os.path.join(tmp, f)), rd(os.path.join(OUT, f))
        same = len(a) == len(b) and np.abs(a - b).max() == 0
        ok &= same
        print(f'{f}: {len(a)} hours, ' + ('identical to data/madrid/' if same else 'DIFFERENT from data/madrid/'))
        if '--write' in sys.argv: shutil.copy(os.path.join(tmp, f), os.path.join(OUT, f))
print('Madrid inputs reproduced from the raw files.' if ok else 'Differences found (see above).')
