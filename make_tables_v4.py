"""LaTeX tables of U-1 v4 from results/results_v4.json -> paper/tab_*.tex"""
import json, os
import u1core as c
R = json.load(open(c.path('results', 'results_v4.json'))); OUT = c.path('paper')
S = ('monteria', 'madrid'); N = {'monteria': 'Monter\\\'ia', 'madrid': 'Madrid'}
def w(name, s): open(os.path.join(OUT, name), 'w').write(s)

# map cells
L = []
for rho in (0.077, 0.12):
    for lam in (50, 85, 120, 175):
        row = [f'{100*rho:.1f}' if lam == 50 else '', str(lam)]
        for s in S:
            x = R[s]['cells'][f'{lam}|{rho}']
            row += [f"{x['ILR']:.2f} ({x['band'][0]:.2f}--{x['band'][1]:.2f})", f"{x['NPV']:.1f}", f"{x['CAPEX']:.1f}", f"{x['IRR']:.1f}", f"{x['clip']:.1f}"] if x else ['\\multicolumn{5}{c}{no size with NPV $>0$}']
        L.append(' & '.join(row) + ' \\\\')
    if rho == 0.077: L.append('\\midrule')
w('tab_map.tex', '\n'.join(L))

# lower bounds
L = []
for s in S:
    d = R[s]
    L.append(f"{N[s]} & {d['lcoe_min']['ILR']:.2f} & {d['lcoe_min']['LCOE']:.1f} & {d['breakeven_flat_price']:.0f} & {d['irrmax_85']['ILR']:.2f} & {d['irrmax_85']['IRR']:.1f} & {d['irrmax_85']['NPV_loss']:.1f} & {d['cells']['85|0.077']['ILR']:.2f} \\\\")
w('tab_bounds.tex', '\n'.join(L))

# robust
L = []
for s in S:
    r = R[s]['robust']
    for key, lab in (('central', 'Central scenario (85, historical shape)'), ('expected', 'Maximum expected NPV'), ('minimax', 'Minimax regret')):
        L.append(f"{N[s] if key == 'central' else ''} & {lab} & {r[key + '_ILR']:.2f} & {r['mean_NPV'][key]:.1f} & {r['max_regret'][key]:.1f} \\\\")
    if s == 'monteria': L.append('\\midrule')
w('tab_robust.tex', '\n'.join(L))

# futures
F = R['futures']; L = []
for k in ('UPME-23/37', 'UPME-23/37 + duck', 'UPME-25/39', 'UPME-25/39 + duck'):
    x = F[k]
    L.append(f"Monter\\'ia & {k.replace('duck', 'duck curve')} & " + (f"{x['lev_capture']:.1f} & {x['ILR']:.2f} & {x['flat_ILR']:.2f} & {x['NPV']:.1f}" if x['ILR'] else f"-- & \\multicolumn{{3}}{{c}}{{no size with NPV $>0$ (best {x['NPV']:.1f})}}") + ' \\\\')
for k in ('SRM-27/47', 'TYNDP-27/47'):
    x = F[k]; L.append(f"Madrid & {k} & -- & \\multicolumn{{3}}{{c}}{{no size with NPV $>0$ (best {x['best_NPV']:.1f})}} \\\\")
w('tab_future.tex', '\n'.join(L))

# sensitivity
L = []
for k in R['sensitivity_85']['monteria']:
    a, b = R['sensitivity_85']['monteria'][k], R['sensitivity_85']['madrid'][k]
    L.append(f"{k[0].upper() + k[1:].replace('%', '\\%')} & {a:.2f} & {b:.2f} \\\\")
w('tab_sens.tex', '\n'.join(L))

# summary: recommended ILR in five price situations
def cell(x, price):
    if x is None or x.get('ILR') is None: return f"{price} & not built"
    return f"{price} & {x['ILR']:.2f} ({x['band'][0]:.2f}--{x['band'][1]:.2f})"
L = []
for k, lam in enumerate((43, 85, 175)):
    L.append(f"{k+1}. Flat price, first year & " + ' & '.join(cell(R[s]['cells'][f'{lam}|0.077'], str(lam)) for s in S) + ' \\\\')
L.append("4. Past: hourly spot prices & " + ' & '.join(cell(R[s]['backtest'], f"{R[s]['backtest']['mean_price']:.1f}") for s in S) + ' \\\\')
F = R['futures']
for (mo, md, lab) in (('UPME-23/37', 'TYNDP-27/47', 'UPME-23/37 / TYNDP-27/47'), ('UPME-23/37 + duck', None, 'UPME-23/37 with duck curve'), ('UPME-25/39', 'SRM-27/47', 'UPME-25/39 / SRM-27/47'), ('UPME-25/39 + duck', None, 'UPME-25/39 with duck curve')):
    left = cell(F[mo], f"{F[mo]['mean_price']:.1f}")
    right = cell(F[md], f"{F[md]['mean_price']:.1f}") if md else '-- & --'
    L.append(f"5. Future: {lab} & {left} & {right} \\\\")
w('tab_summary.tex', '\n'.join(L))
print('tables written')
