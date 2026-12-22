"""Replicates SizingCordobaOnlyPV (U-1, OnlyPV): NPV-optimal DC size of a PV plant behind a 100 MW POI.
Input: colA.npy = hourly AC output (W) of a 120 MWdc plant, PVGIS-ERA5 Monteria 2005-2023 (column A of PVsizing.xlsx)."""
import numpy as np, numpy_financial as npf, json, sys
u = np.load('colA.npy') / 120e6                  # per-unit output (MW per MWdc)
NY = 19; POI = 100.0                             # years in series; POI limit (MW)
i, e, n = 0.077, 0.025, 20
Cpv, Cinv, SC, OM = 388.0, 48.0, 1.2, 12.5       # US$/kW, US$/kW, soft-cost multiplier, US$/kW-yr
crf = i*(1+i)**n/((1+i)**n-1); ir = (i-e)/(1+e); crfe = (1+e)*ir*(1+ir)**n/((1+ir)**n-1)

def kpis(P, lam, inv_all=True, sheet=True):
    gen = u*P                                      # MW
    inj = np.minimum(gen, POI)
    W = inj.sum()/NY                               # MWh/yr injected (sheet divides by 365*19 days)
    Wraw = gen.sum()/NY
    if sheet:                                      # sheet: /365/19 days, i.e. 6935 days per 19 years
        W = inj.sum()/(365*NY); W *= 365; Wraw = gen.sum()/(365*NY)*365
    capex = (Cpv*P*1e3 + (Cinv*POI*1e3 if inv_all else 0))*SC   # US$
    opex = OM*P*1e3
    rev = W*lam
    npv = (rev-opex)/crfe - capex                  # sheet formula (escalated annuity)
    cf = rev-opex
    irr19 = npf.irr([-capex]+[cf]*19)              # sheet: 19 flat years
    irr20 = npf.irr([-capex]+[cf]*20)
    irr20e = npf.irr([-capex]+[cf*(1+e)**(k-1) for k in range(1,21)])  # consistent with CRFe
    nper = npf.nper(i, cf, -capex)                 # sheet "PBT" (discounted payback)
    lcoe_sheet = (capex+opex/crfe)/(W/crf)
    lcoe_std = (capex*crf+opex)/W
    return dict(P=P, ILR=P/POI, W_GWh=W/1e3, clip=1-W/Wraw, rev_M=rev/1e6, capex_M=capex/1e6, NPV_M=npv/1e6,
                IRR19=irr19, IRR20=irr20, IRR20esc=irr20e, PBT_disc=nper, PBT_simple=capex/rev,
                LCOE_sheet=lcoe_sheet, LCOE_std=lcoe_std)

if __name__ == '__main__':
    out = {}
    grid = list(range(120, 406, 15))
    for lam in (50, 75, 100, 125, 150, 175, 200):
        rows = [kpis(P, lam) for P in grid]
        best = max(rows, key=lambda r: r['NPV_M'])
        fine = [kpis(P, lam) for P in range(100, 501, 1)]
        bestf = max(fine, key=lambda r: r['NPV_M'])
        out[lam] = dict(grid=rows, best_grid=best, best_fine=bestf)
    json.dump(out, open('results_onlypv.json', 'w'), indent=1, default=float)
    for lam, d in out.items():
        b, f = d['best_grid'], d['best_fine']
        print(f"lam={lam:3d}  grid best P={b['P']} NPV={b['NPV_M']:.1f}  fine best P={f['P']} NPV={f['NPV_M']:.1f}")
