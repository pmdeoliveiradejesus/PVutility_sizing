# PVutility_sizing — v5: a marginal-yield decomposition of the inverter loading ratio behind a fixed POI

Companion code and data of *"How much DC capacity behind a fixed grid connection? A marginal-yield decomposition of the inverter loading ratio of merchant PV plants"* (P. M. De Oliveira-De Jesus, submitted to Solar Energy).

**Reproduce everything:** `python correr_todo.py` (about 5 min, including the robustness runs of `block_b.py`; `python correr_todo.py --rapido` skips them, about 20 s).

**Satellite validation (Montería):** `data/nsrdb/` holds the NSRDB GOES PSM v4 30-min data (NREL, public; downloaded with `data/nsrdb/bajar_nsrdb_monteria.py`, which needs your own free API key from developer.nlr.gov in `nrel_key.txt`, never committed). `prep_nsrdb.py` computes the PV output with pvlib, on fixed tilt and on single-axis trackers, (`pip install pvlib`); `correr_todo.py` runs it if needed.

**Raw data (Madrid):** `data/raw/madrid/` holds the raw PVGIS-SARAH3 output (`2005_2023_database.xlsx`, sheet PVoutput, UTC) and the nominal OMIE day-ahead prices (`omie_spot_espana_2005_2023_raw.csv`), with the scripts that downloaded them (`omie_descarga.py`; `esios_descarga.py` needs your own e-sios token in `esios_token.txt` or `ESIOS_TOKEN`, never committed) and the e-sios indicator 805 for 2014–2017 as an independent check (`esios805.csv`, `validar_805.py`). `python prep_madrid.py` rebuilds the Madrid series of `data/madrid/` with `construir_entradas_multianual.py` (civil time, 29 February removed, INE CPI to 2024 euros) and checks that they are identical; `correr_todo.py` runs this check first.

**Raw data (Montería):** `data/raw/monteria/` holds the PVGIS-ERA5 hourly output of a 120 MWp array at 8.759 N, 75.874 W (19 % losses, 2005–2023, UTC), exported verbatim from the author's original spreadsheet model, where the PVGIS download was pasted; `python prep_monteria.py` checks that `data/colA.npy` is identical to it. The XM spot prices (`data/precio_bolsa_horario_2005_2023.csv`) are the raw nominal series, deflated in `run_v5.py`.

**Robustness runs:** `python block_b.py` reruns the whole analysis without the inverter DC/AC limit, with a limit of 2.5, with a PV cost of 620 US$/kWdc, with sharper Montería peaks (0.85 and 0.90 per kWdc), with stylized sub-hourly variability, with the NSRDB series for Montería on fixed tilt and on single-axis trackers (with and without a tracker cost premium), with corporate tax (35 % Colombia, 25 % Spain; straight-line or accelerated depreciation), with Colombian spot prices net of 10 or 20 US$/MWh, with a stress-test sub-hourly clipping loss of 3 % or 5.5 % at ILR 2 (alone, with tax and with a PV cost of 620 US$/kWdc), with the PV series shifted ±30 min and with joint adverse assumptions, and writes `results/block_b_summary.csv` (a few minutes).

## Reproduce
```
pip install numpy pandas matplotlib numpy_financial
python run_v5.py          # every number -> results/results_v5.json, results/*.csv, results/map_*.npz (about 15 s)
python make_figs_v5.py    # figures/ (pdf, png)
python make_tables_v5.py  # paper/tab_*.tex
cp figures/*.pdf paper/ && cd paper && pdflatex SizingPV_POI_v5 && bibtex SizingPV_POI_v5 && pdflatex SizingPV_POI_v5 && pdflatex SizingPV_POI_v5
```

## Files
- `u1core.py` — data loaders, calendars and time conventions (Montería PVGIS-ERA5 UTC → UTC−5; Madrid PVGIS-SARAH3 CET → civil time to match OMIE; Madrid series 8760 h/yr without 29 February; stored Madrid prices in constant 2024 EUR; the Montería series, stored with 19% PVGIS losses, is rescaled to the common 17.76% total losses of both sites).
- `u1map.py` — cost model (Ember benchmark; inverter DC/AC ≤ 2; grid 76 US$/kW of POI; soft costs 10 %; degradation 0.5 %/yr as a smaller effective plant), NPV, optimum and band (1 % of CAPEX), LCOE with degraded energy, annualized DC cost c_dc and the marginal-yield rule `rule_ilr`.
- `run_v5.py` — A map, rule vs enumeration, bounds, break-even, elasticities; B parametric duck curve and marginal capture price; C decision under uncertainty (three scenario sets, regret including not building); D historical spot prices (XM 2005–2023, OMIE 2007–2024) and consistency test; E rolling out-of-sample test; F forward cases; G sensitivity; H price variability.
- `data/` — hourly PV per kWdc, spot prices, OMIE 2024, future price series, TMY.

Prices: COP deflated with DANE CPI, 4 071 COP/US$ (BanRep TRM 2024 average); EUR at 1.1 US$/EUR (ECB 2024 average 1.082 changes the Madrid optimum by 0.01).
