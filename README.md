# Near-optimal inverter load ratios for merchant PV plants: evidence from Colombia and Spain

Code and data of paper **U-1** (target journal: *Solar Energy*). A utility-scale PV plant without storage sits behind a 100 MW
point of interconnection (POI). The scripts search the DC capacity (inverter load ratio, ILR = P_dc / 100 MW) in steps of
1 MWdc and report two designs:

- **1st best (optimum):** the size that maximizes the NPV.
- **2nd best (near-optimal):** the smallest size whose NPV is at least 95 % of the maximum. It needs less CAPEX and has a
  higher IRR and a shorter discounted payback than the optimum.

Case study 1 is Montería (Córdoba, Colombia) and case study 2 is Madrid (Spain).

## Model

- Injected power: `P_t = min(u_t * P_dc, 100 MW)`, with `u_t` the hourly AC output per MWdc.
- CAPEX = (388 US$/kWdc · P_dc + 48 US$/kW · 100 MW) · 1.2 (soft costs); OPEX = 12.5 US$/kWdc-year.
- Discount rate 7.7 %, lifetime 20 years, price and OPEX indexed at 2.5 %/year.
- NPV = (W·λ − OPEX)/CRF_e − CAPEX, where λ is the first-year price and CRF_e the capital recovery factor of an escalating
  cash flow. The IRR is computed on the same escalated 20-year cash flow.
- Asset LCOE with escalated energy: LCOE = (CAPEX·CRF_e + OPEX)/W. It is a first-year indexed price: NPV ≥ 0 ⇔ λ ≥ LCOE.
- Discounted payback: first (interpolated) year in which the cumulative discounted cash flow reaches the CAPEX.

## Data

| File | Content | Source |
|---|---|---|
| `colA.npy` | Hourly AC output (W) of a 120 MWdc plant, Montería, 2005–2023 (166 536 h) | PVGIS-ERA5, column A of the original `PVsizing.xlsx` |
| `PpvuCordobaERAS20052023_localtime.inc` | Average-year PV output per unit, Montería (not used for sizing: it underestimates clipping) | PVGIS-ERA5 |
| `precio_bolsa_horario_2005_2023.csv` | Hourly Colombian spot price, nominal COP/kWh | XM |
| `madrid/PpvuMadridSarah20052023_localtime17years.inc` | Hourly PV output per kWp, Madrid, 2007–2023 | PVGIS-SARAH3 |
| `madrid/PpvuMadridSarah20052023_localtimefuturo_tmy.inc` | TMY PV output repeated 2028–2047 | PVGIS-SARAH3 |
| `madrid/lambda_spain_localtime_17years.inc` | Hourly OMIE day-ahead price 2007–2023, nominal EUR/kWh (HIST-07/23) | OMIE |
| `madrid/lambda_spain_localtime_futuro_tmy.inc` | Hourly price 2028–2047, constant 2024 EUR/kWh (SRM-27/47) | Naval et al. regression |
| `madrid/lambda_spain_localtime_futuro_tyndp.inc` | Hourly price 2028–2047, constant 2024 EUR/kWh (TYNDP-27/47) | ENTSO-E TYNDP 2024 |

The original spreadsheet `PVsizing.xlsx` (61 MB) is not included because of GitHub's file-size limit for web uploads;
`colA.npy` contains the only column the scripts need. `pv_sizing_criteria.py` rebuilds `colA.npy` from the spreadsheet if
the spreadsheet is present and `colA.npy` is not.

Exchange rates: 1.1 US$/EUR (Spain) and 4 071 COP/US$ (Colombia). Deflation to 2024: Spanish CPI (INE) and Colombian CPI
(DANE), mid-year approximation.

## How to run (Python 3 with numpy, pandas, numpy-financial, matplotlib, openpyxl)

From this folder:

```
python replicate_onlypv.py            # replication of the original spreadsheet (results_onlypv.json)
python pv_sizing_criteria.py          # 1st and 2nd best at several prices (sizing_criteria_results.csv)
python pv_sizing_vs_price.py          # price sweep 10-200 US$/MWh (sizing_vs_price.csv)
python pv_sizing_historical.py        # back-test with XM spot prices 2005-2023 in 2024 US$ (historical_by_year.csv)
python pv_sizing_historical_prices.py # summary of the XM price series
python build_tmy_pv.py                # TMY of PV output for Monteria (tmy_pv_monteria.csv)
python pv_sizing_future.py            # 2028-2047 with UPME projections, with and without duck curve (future_results.csv)
python fig_historical.py
python fig_capture_curve.py           # fig_capture_summary.pdf
python make_paper_figures.py          # paper figures and paper_numbers.json
python fig_concept_second_best.py     # Fig. 1 (conceptual)
python fig_npv_irr_pbt_ilr.py monteria colA.npy fig_npv_irr_pbt_monteria
cd madrid
python pv_sizing_madrid.py            # Madrid: price sweep, back-test 2007-2023 and future cases
python fig_madrid.py
python ../fig_npv_irr_pbt_ilr.py madrid PpvuMadridSarah20052023_localtime17years.inc fig_npv_irr_pbt_madrid
```

Note on column names: in `sizing_vs_price.csv` the column `first` holds the **2nd best** (NPV ≥ 95 % of the maximum) and
`opt` the 1st best; the names are kept for compatibility with earlier versions. The column `second` (marginal-IRR rule)
belongs to a rule that was dropped and is not used in the paper.

## Use of AI tools

The scripts were written and checked with the help of Claude (Anthropic); the literature search was supported by
Perplexity. All results, references and the research gap were verified by the authors.
