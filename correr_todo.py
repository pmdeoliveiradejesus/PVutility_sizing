"""Reproduce every number, table and figure of the paper (about 30 s on a laptop).

Usage:  python correr_todo.py
Needs:  numpy, pandas, matplotlib, numpy_financial  (pip install numpy pandas matplotlib numpy-financial)
Output: results/results_v5.json (+ csv/npz), paper/tab_*.tex, paper/fig_*.pdf
"""
import os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
for script in ('run_v5.py', 'make_tables_v5.py', 'make_figs_v5.py'):
    t0 = time.time(); print(f'>> {script} ...', flush=True)
    r = subprocess.run([sys.executable, os.path.join(HERE, script)], cwd=HERE)
    if r.returncode: sys.exit(f'{script} failed (code {r.returncode})')
    print(f'   done in {time.time()-t0:.1f} s')
print('All results reproduced.')
