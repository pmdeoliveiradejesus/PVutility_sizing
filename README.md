# PVutility_sizing — v4: decision map of inverter loading ratios behind a fixed POI

Companion code and data of *"How much DC capacity behind a fixed grid connection? A decision map of inverter loading ratios for merchant PV plants in Colombia and Spain"* (P. M. De Oliveira-De Jesus, submitted to Solar Energy).

## Reproduce
```
pip install numpy pandas matplotlib numpy_financial
python run_v4.py          # all numbers -> results/results_v4.json, results/*.csv, results/map_*.npz (~1 min)
python make_figs_v4.py    # figures/ (pdf, png)
python make_tables_v4.py  # paper/tab_*.tex
cp figures/*.pdf paper/ && cd paper && pdflatex SizingPV_POI_v4 && bibtex SizingPV_POI_v4 && pdflatex SizingPV_POI_v4 && pdflatex SizingPV_POI_v4
```

## Files
- `u1core.py` — data loaders and time conventions (Montería PVGIS-ERA5 UTC → UTC−5; Madrid PVGIS-SARAH3 CET → civil time with DST to match OMIE), CRF, CRFe, LCOE (BtM-00 definition).
- `u1map.py` — cost model (Ember benchmark; inverter DC/AC ≤ 2; grid 76 US$/kW of POI; soft costs 10 %; degradation 0.5 %/yr as a smaller effective plant), NPV, NPV-optimal size and 1 % band, IRR.
- `run_v4.py` — A decision map, LCOE/IRR lower bounds; B parametric duck curve (equal average vs equal capture price); C robust choice (9 scenarios, expected NPV, minimax regret); D back-tests with XM 2005–2023 and OMIE 2007–2023 (real 2024 US$, MAD and signed bias); E forward looks (UPME-23/37, UPME-25/39 ± duck; Madrid SRM-27/47, TYNDP-27/47); F sensitivity.
- `data/` — hourly PV per kWdc, spot prices, future price series, TMY.

Prices: COP deflated with DANE CPI, 4 071 COP/US$; EUR deflated with INE CPI, 1.1 US$/EUR.
