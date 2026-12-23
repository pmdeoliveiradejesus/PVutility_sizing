"""Reproduce every number, table and figure of the paper.

Usage:  python correr_todo.py            (everything, including the robustness runs of block_b.py: about 5 min)
        python correr_todo.py --rapido   (without the robustness runs: about 20 s; Table 6 keeps the last summary)
Needs:  numpy, pandas, matplotlib, numpy_financial  (pip install numpy pandas matplotlib numpy-financial)
Output: results/results_v5.json (+ csv/npz), results/block_b_summary.*, paper/tab_*.tex, paper/fig_*.pdf
"""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
steps = (['prep_nsrdb.py'] if not all(os.path.exists(os.path.join(HERE, 'data', f)) for f in ('monteria_nsrdb_30min.npy', 'monteria_nsrdb_track_30min.npy')) else []) + ['prep_madrid.py', 'prep_monteria.py', 'run_v5.py'] + ([] if '--rapido' in sys.argv else ['block_b.py']) + ['make_tables_v5.py', 'make_figs_v5.py']
for script in steps:
    t0 = time.time(); print(f'>> {script} ...', flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE)
    if r.returncode: sys.exit(f'{script} failed (code {r.returncode})')
    print(f'   done in {time.time()-t0:.1f} s')
print('All results reproduced.')
