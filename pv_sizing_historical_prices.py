import numpy as np, pandas as pd
# DANE CPI, annual change December-December (%)
CPI = {2005: 4.85, 2006: 4.48, 2007: 5.69, 2008: 7.67, 2009: 2.00, 2010: 3.17, 2011: 3.73, 2012: 2.44, 2013: 1.94, 2014: 3.66,
       2015: 6.77, 2016: 5.75, 2017: 4.09, 2018: 3.18, 2019: 3.80, 2020: 1.61, 2021: 5.62, 2022: 13.12, 2023: 9.28, 2024: 5.20}
TRM = 4071.0                     # COP/USD, 2024 average (assumption; BtM-09 uses 3 915)
def to2024(y):                   # annual-average index ratio, mid-year approximation
    f = np.prod([1 + CPI[k]/100 for k in range(y + 1, 2025)])
    return f * np.sqrt((1 + CPI[y]/100) / (1 + CPI[2024]/100))
d = pd.read_csv('precio_bolsa_horario_2005_2023.csv', parse_dates=['timestamp_local'])
yr = d.timestamp_local.dt.year.values
p = d.precio_cop_kwh.values * np.array([to2024(y) for y in yr]) * 1000 / TRM      # US$2024/MWh
