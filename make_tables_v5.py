"""LaTeX table bodies of U-1 v5 from results/results_v5.json -> paper/tab_*.tex"""
import json, os
import u1core as c
R = json.load(open(c.path('results', 'results_v5.json'))); OUT = c.path('paper'); os.makedirs(OUT, exist_ok=True)
S = ('monteria', 'madrid'); N = {'monteria': "Monter\\'ia", 'madrid': 'Madrid'}; I = 0.077
def w(name, s): open(os.path.join(OUT, name), 'w').write(s + '\n')
def band(x): return f"{x['ILR']:.2f} ({x['band'][0]:.2f}--{x['band'][1]:.2f})"

# map points
L = []
for rho in (I, 0.12):
    for k, lam in enumerate((43, 50, 85, 120, 175)):
        row = [f'{100*rho:.1f}' if k == 0 else '', str(lam), f"{1e3*R['c_dc'][str(rho)]/lam:.0f}"]
        for s in S:
            x = R[s]['cells'][f'{lam}|{rho}']
            row += [band(x), f"{x['NPV']:.1f}", f"{x['IRR']:.1f}", f"{x['clip']:.1f}"] if x else ['\\multicolumn{4}{c}{not built}']
        L.append(' & '.join(row) + ' \\\\')
    if rho == I: L.append('\\midrule')
w('tab_map.tex', '\n'.join(L))

# lower bounds and break-even
L = []
for s in S:
    d = R[s]; be = d['breakeven']
    L.append(f"{N[s]} & {d['lcoe_min']['ILR']:.2f} & {d['lcoe_min']['LCOE']:.1f} & " + ' & '.join(f"{be[str(r)]['price']:.1f}" for r in (I, 0.1, 0.12, 0.15)) +
             f" & {d['irrmax_85']['ILR']:.2f} & {d['irrmax_85']['IRR']:.1f} & {d['irrmax_85']['NPV_loss']:.1f} & {d['cells'][f'85|{I}']['ILR']:.2f} \\\\")
w('tab_bounds.tex', '\n'.join(L))

# robust
LAB = {'level_only': 'Price level only', 'level_x_shape_equal_average': 'Level $\\times$ shape, same mean price', 'level_x_shape_equal_capture': 'Level $\\times$ shape, same capture price'}
L = []
for s in S:
    for q, (key, v) in enumerate(R[s]['robust'].items()):
        L.append(f"{N[s] if q == 0 else ''} & {LAB[key]} & {v['central_ILR']:.2f} & {v['expected_ILR']:.2f} & {v['minimax_ILR']:.2f} & {v['max_regret']['central']:.1f} & {v['max_regret']['minimax']:.1f} \\\\")
    if s == 'monteria': L.append('\\midrule')
w('tab_robust.tex', '\n'.join(L))

# history and out-of-sample
L = []
for s in S:
    h = R[s]['history']
    L.append(f"{N[s]} & {h['years'][0]}--{h['years'][1]} & {h['mean_price']:.1f} & {band(h)} & {h['NPV']:.1f} & {h['dev_capture']['bias']:+.1f} & {h['dev_capture']['mad']:.1f} & {h['dev_capture']['max']:.0f} & {h['dev_marginal']['mad']:.1f} & {h['dev_marginal']['max']:.0f} \\\\")
w('tab_history.tex', '\n'.join(L))
L = []
RL = [('past_hourly', 'Optimum with the previous 5 years of hourly prices'),
      ('past_flat_capture', "Flat map at the previous 5 years' plant capture price"),
      ('past_mean_flat', "Flat map at the previous 5 years' mean price"),
      ('LCOE_min', 'Minimum-LCOE ratio'), ('ILR_1.3', 'Conventional ratio, ILR 1.3'),
      ('MID', '\\midrule\n\\multicolumn{7}{l}{\\emph{Future mean price known; price shape from the previous 5 years}} \\\\'),
      ('oracle_mean_flat', 'Flat map at the future mean price (no shape)'),
      ('oracle_capture', 'Flat map at the future mean $\\times$ past capture factor'),
      ('oracle_marginal', 'Flat map at the future mean $\\times$ past $\\lambda_m$/mean ratio'),
      ('MID', '\\midrule\n\\multicolumn{7}{l}{\\emph{Window of the hourly optimum}} \\\\'),
      ('past_hourly_K1', 'Previous year'), ('past_hourly_K3', 'Previous 3 years'), ('past_hourly_Kexp', 'All previous years (expanding)'),
      ('MID', '\\midrule\n\\multicolumn{7}{l}{\\emph{Fixed flat price chosen ex post (illustration of NPV flatness, not a rule)}} \\\\')] + \
     [(f'fixed_{F}', f'Flat map at {F} \\usd/MWh') for F in (50, 60, 70, 85, 100, 120)]
for key, lab in RL:
    if key == 'MID': L.append(lab); continue
    row = [lab]
    for s in S:
        v = R['out_of_sample'][s]['summary'][key]; row += [f"{v['mean_regret_pct']:.1f}", f"{v['mean_regret']:.1f}", f"{v['max_regret']:.1f}"]
    L.append(' & '.join(row) + ' \\\\')
w('tab_oos.tex', '\n'.join(L))

# futures
F = R['futures']; L = []
for k, x in F.items():
    nm = k.replace(' (stress, capped)', ' (stress)')
    if x['ILR']:
        L.append(f"{N[x['site']]} & {nm} & {x['mean_price']:.1f} & {x['lev_capture']:.1f} & {x['ILR']:.2f} ({x['band'][0]:.2f}--{x['band'][1]:.2f}) & {x['map_ILR']:.2f} & {x['lev_marginal']:.1f} & {x['map_marg_ILR']:.2f} & {x['NPV']:.1f} \\\\")
    else:
        L.append(f"{N[x['site']]} & {nm} & {x['mean_price']:.1f} & -- & \\multicolumn{{4}}{{c}}{{not built}} & {x['NPV']:.1f} \\\\")
w('tab_future.tex', '\n'.join(L))

# sensitivity
L = []
for k in R['sensitivity_85']['monteria']:
    a, b = R['sensitivity_85']['monteria'][k], R['sensitivity_85']['madrid'][k]
    f = lambda v: f"{v:.2f}" if v is not None else '--'
    L.append(f"{k.replace('%', '\\%').replace('US$', '\\usd')} & {a['ILR']:.2f} & {f(a['rule'])} & {b['ILR']:.2f} & {f(b['rule'])} \\\\")
w('tab_sens.tex', '\n'.join(L))

# summary: recommended ILR in five situations, one panel per site
def cell(x): return band(x) if x and x.get('ILR') else 'not built'
for s in S:
    d = R[s]; L = []
    for k, lam in enumerate((43, 85, 175)):
        x = d['cells'][f'{lam}|{I}']; L.append(f"{k+1}. Flat price & first-year, indexed & {lam} & {cell(x)} & {x['NPV']:.1f} \\\\" if x else
                                             f"{k+1}. Flat price & first-year, indexed & {lam} & not built & {d['cells'][f'{lam}|{I}|best']['NPV']:.1f} \\\\")
    h = d['history']; L.append(f"4. Past: {h['years'][0]}--{h['years'][1]} spot prices & hourly, real 2024 & {h['mean_price']:.1f} & {cell(h)} & {h['NPV']:.1f} \\\\")
    if s == 'madrid':
        y = d['year2024']; L.append(f"\\phantom{{4. }}Past: 2024 spot prices & hourly, real 2024 & {y['mean_price']:.1f} & {y['ILR']:.2f} ({y['band'][0]:.2f}--{y['band'][1]:.2f}) & {y['NPV']:.1f} \\\\")
    for k, x in F.items():
        if x['site'] != s: continue
        nm = k.replace(' (stress, capped)', ' (stress)').replace(' (stress)', ' (stress)')
        L.append(f"{'5. Future: ' if k.startswith(('UPME-23/37', 'SRM')) and 'duck' not in k else '\\phantom{5. }Future: '}{nm} & hourly, real 2024 & {x['mean_price']:.1f} & {cell(x)} & {x['NPV']:.1f} \\\\")
    w(f'tab_summary_{s}.tex', '\n'.join(L))
print('tables written')

# robustness (block B): needs results/block_b_summary.json from block_b.py
fb = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'block_b_summary.json')
if os.path.exists(fb):
    B = json.load(open(fb)); L = []
    LAB = {'base': 'Base case', 'noinv': 'No inverter DC/AC limit', 'inv25': 'Inverter DC/AC limit 2.5', 'cost620': 'PV cost 620 \\usd/kW$_{dc}$ (+60\\%)',
           'peak085': "Monter\\'ia peak sharpened to 0.85 per kW$_{dc}$", 'peak090': "Monter\\'ia peak sharpened to 0.90 per kW$_{dc}$",
           'sub025': 'Sub-hourly variability, $\\kappa = 0.25$', 'sub050': 'Sub-hourly variability, $\\kappa = 0.50$',
           'nsrdb': "Monter\\'ia with NSRDB satellite data",
           'track': "Monter\\'ia, NSRDB, single-axis tracker", 'track_cost': "Same, tracker premium 70 \\usd/kW$_{dc}$",
           'tax_col': 'Corporate tax 35\\% (Col.), 25\\% (Spain), 20-year depreciation', 'tax_col_acc': 'Corporate tax 35\\%, accelerated depreciation (Col.)',
           'ded10': 'Colombian price minus 10 \\usd/MWh', 'ded20': 'Colombian price minus 20 \\usd/MWh',
           'clip30': 'Sub-hourly clipping loss 3\\% at ILR 2', 'clip55': 'Sub-hourly clipping loss 5.5\\% at ILR 2',
           'taxclip_col': 'Corporate tax and clipping loss 3\\%', 'taxclip620_col': 'Corporate tax, clipping loss 3\\% and PV cost 620',
           'shiftp30': 'PV series 30 min later', 'shiftm30': 'PV series 30 min earlier',
           'joint': "PV cost 620 and Monter\\'ia peak 0.90", 'joint_clip': "PV cost 620, Monter\\'ia peak 0.90 and clipping loss 3\\%"}
    R6 = {}
    for k in LAB:
        f6 = os.path.join(os.path.dirname(fb), 'results_v5.json' if k == 'base' else f'results_v5_{k}.json')
        if os.path.exists(f6): R6[k] = json.load(open(f6))['out_of_sample']
    for k, lab in LAB.items():
        if k not in B: continue
        row = [lab]
        for s in S:
            kk = k.replace('_col', '_esp') if (k in ('tax_col', 'taxclip_col', 'taxclip620_col') and s == 'madrid') else k     # tax row: each site with its own rate
            if kk not in B: row += ['--']*5; continue
            x = B[kk][s]
            if (k.startswith(('peak', 'track', 'ded')) or k in ('nsrdb', 'tax_col_acc')) and s == 'madrid': row += ['--']*5; continue
            if kk not in R6:
                f6 = os.path.join(os.path.dirname(fb), f'results_v5_{kk}.json')
                if os.path.exists(f6): R6[kk] = json.load(open(f6))['out_of_sample']
            o = R6[kk][s]['summary'] if kk in R6 else None
            built = f"{o['past_hourly']['mean_regret_pct_built']:.1f}" if o and o['past_hourly']['mean_regret_pct_built'] is not None else '--'
            nb = f"{o['past_hourly']['n_not_built']}" if o else '--'
            row += [f"{x['ILR_85']:.2f}", f"{x['history_ILR']:.2f}", built, nb, f"{x['oos_ILR1.3_mean_pct']:.0f}"]
        L.append(' & '.join(row) + ' \\\\')
    w('tab_robustness.tex', '\n'.join(L))
