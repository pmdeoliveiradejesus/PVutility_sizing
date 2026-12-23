"""Block B robustness runs (round-5 reviews): reruns the whole analysis of run_v5.py under each scenario and
writes a comparison to results/block_b_summary.csv and results/block_b_summary.json.

Usage:  python block_b.py            (all scenarios, a few minutes; the sub-hourly cases are the slowest)
        python block_b.py noinv peak090   (only the scenarios named)

Scenarios
  base       as in the paper
  noinv      no inverter DC/AC limit (r_inv removed: no cost step at ILR 2.0)
  inv25      inverter DC/AC limit 2.5
  cost620    PV cost 620 US$/kWdc (+60 %) as an alternative base case
  peak085    Monteria hourly series sharpened (power transform, same annual energy) to a peak of 0.85 per kWdc
  peak090    same, peak 0.90 per kWdc (the Madrid SARAH3 peak)
  sub025     stylized sub-hourly variability (12 five-minute values per hour), kappa = 0.25
  sub050     same, kappa = 0.50
  nsrdb      Monteria with the NSRDB satellite series (NREL GOES PSM v4, prep_nsrdb.py) instead of PVGIS-ERA5
  shiftp30   PV series shifted 30 min later against the prices (timestamp convention), both sites
  shiftm30   PV series shifted 30 min earlier
  joint      PV cost 620 US$/kWdc and Monteria peak 0.90 together
  joint_sub  joint plus sub-hourly variability kappa = 0.50
Each scenario writes results/results_v5_<name>.json; the paper's results_v5.json is not touched.
"""
import os, sys, json, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')
SCEN = {'base': {}, 'noinv': {'U1_COST': json.dumps({'ilr_inv': 1e9})}, 'inv25': {'U1_COST': json.dumps({'ilr_inv': 2.5})},
        'cost620': {'U1_COST': json.dumps({'Cpv': 620.0})}, 'peak085': {'U1_MONT_PEAK': '0.85'}, 'peak090': {'U1_MONT_PEAK': '0.90'},
        'sub025': {'U1_SUBHOURLY': '0.25'}, 'sub050': {'U1_SUBHOURLY': '0.50'},
        'nsrdb': {'U1_MONT_SRC': 'nsrdb'},
        'shiftp30': {'U1_SHIFT': '0.5'}, 'shiftm30': {'U1_SHIFT': '-0.5'},
        'joint': {'U1_MONT_PEAK': '0.90', 'U1_COST': json.dumps({'Cpv': 620.0})},
        'joint_sub': {'U1_MONT_PEAK': '0.90', 'U1_COST': json.dumps({'Cpv': 620.0}), 'U1_SUBHOURLY': '0.50'}}
todo = [a for a in sys.argv[1:] if a in SCEN] or list(SCEN)

for name in todo:
    t0 = time.time(); print(f'>> {name} ...', flush=True)
    env = dict(os.environ, U1_TAG='' if name == 'base' else f'_{name}', **SCEN[name])
    if name == 'base' and os.path.exists(os.path.join(RES, 'results_v5.json')):
        print('   base: using existing results/results_v5.json'); continue
    r = subprocess.run([sys.executable, os.path.join(HERE, 'run_v5.py')], cwd=HERE, env=env, stdout=subprocess.DEVNULL)
    if r.returncode: sys.exit(f'{name} failed')
    print(f'   done in {time.time()-t0:.0f} s', flush=True)

def pick(d, s):
    x = d[s]; ce = lambda l: (x['cells'].get(f'{l}|0.077') or {}).get('ILR')
    duck = {(round(r['cf'], 2), r['comp']): r.get('ILR_0.077') for r in x['duck']['rows']}
    o = d['out_of_sample'][s]['summary']; rb = x['robust']
    return {'yield': round(x['yield']), 'peak': round(x['peak'], 3), 'clip_start': x['clip_start_ilr'],
            'ILR_43': ce(43), 'ILR_85': ce(85), 'band_85': x['cells']['85|0.077']['band'], 'ILR_175': ce(175),
            'ILR_12pct_85': (x['cells'].get('85|0.12') or {}).get('ILR'), 'LCOE_min_ILR': x['lcoe_min']['ILR'],
            'history_ILR': x['history']['ILR'], 'duck_0.6_equal_average': duck.get((0.6, 'equal_average')),
            'duck_0.6_equal_capture': duck.get((0.6, 'equal_capture')),
            'oos_past5_mean_pct': round(o['past_hourly']['mean_regret_pct'], 2), 'oos_ILR1.3_mean_pct': round(o['ILR_1.3']['mean_regret_pct'], 1),
            'oos_LCOEmin_mean_pct': round(o['LCOE_min']['mean_regret_pct'], 1),
            'robust_minimax_level': rb['level_only']['minimax_ILR'], 'robust_minimax_eqavg': rb['level_x_shape_equal_average']['minimax_ILR'],
            'robust_minimax_eqcap': rb['level_x_shape_equal_capture']['minimax_ILR']}
OUT = {}
for name in SCEN:
    f = os.path.join(RES, 'results_v5.json' if name == 'base' else f'results_v5_{name}.json')
    if os.path.exists(f):
        d = json.load(open(f)); OUT[name] = {s: pick(d, s) for s in ('monteria', 'madrid')}
json.dump(OUT, open(os.path.join(RES, 'block_b_summary.json'), 'w'), indent=1)
keys = list(next(iter(OUT.values()))['monteria'])
with open(os.path.join(RES, 'block_b_summary.csv'), 'w') as fh:
    fh.write('scenario,site,' + ','.join(keys) + '\n')
    for name, v in OUT.items():
        for s, row in v.items(): fh.write(f'{name},{s},' + ','.join(str(row[k]).replace(',', ';') for k in keys) + '\n')
print('\nILR at 85 US$/MWh (Monteria / Madrid):')
for name, v in OUT.items(): print(f'  {name:8s} {v["monteria"]["ILR_85"]} / {v["madrid"]["ILR_85"]}   history {v["monteria"]["history_ILR"]} / {v["madrid"]["history_ILR"]}')
print('Written: results/block_b_summary.csv and .json')
