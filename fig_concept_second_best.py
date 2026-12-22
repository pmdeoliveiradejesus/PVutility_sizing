"""Conceptual figure for the Introduction of U-1: why a near-optimal (2nd best) ILR can beat the NPV optimum.
Curve shapes come from the Monteria model at 175 US$/MWh (same model as fig_npv_irr_pbt_ilr.py), shown without
y-axis values so that the figure reads as a generic illustration."""
import numpy as np, numpy_financial as npf, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
pv = np.load('colA.npy') / 120e6; NY = len(pv)//8760
POI, i, e, n, lam = 100.0, 0.077, 0.025, 20, 175.0
P = np.arange(100, 401); ilr = P/POI
W = np.array([np.minimum(pv*p, POI).sum()/NY for p in P])
capex = (388*P + 48*POI)*1e3*1.2; cf = W*lam - 12.5*P*1e3
cum = np.cumsum((1+e)**np.arange(n)/(1+i)**np.arange(1, n+1))
npv = cf*cum[-1] - capex
irr = np.array([npf.irr([-capex[j]] + list(cf[j]*(1+e)**np.arange(n))) for j in range(len(P))])
def dp(c, k):
    s = c*cum; j = np.argmax(s >= k); p0 = s[j-1] if j else 0; return j + (k-p0)/(s[j]-p0)
pb = np.array([dp(cf[j], capex[j]) for j in range(len(P))])
k1 = int(npv.argmax()); k2 = int(np.argmax(npv >= .95*npv[k1]))
OPT, SEC, INK = '#d62728', '#257de0', '#333'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.1))
for a, y, t in zip(ax, (npv, irr, pb), ('NPV', 'IRR (profitability)', 'Discounted payback time')):
    a.plot(ilr, y, color=INK, lw=2)
    a.plot(ilr[k1], y[k1], 'o', ms=9, color=OPT, mec='white', mew=1.5, zorder=5)
    a.plot(ilr[k2], y[k2], 'o', ms=9, color=SEC, mec='white', mew=1.5, zorder=5)
    a.set_yticks([]); a.set_xticks([1, 1.5, 2, 2.5, 3, 3.5, 4]); a.set_xlim(1, 4)
    a.set_xlabel('ILR'); a.set_title(t, loc='left', fontsize=9.5)
    a.axvline(ilr[k1], color=OPT, lw=.8, ls=':'); a.axvline(ilr[k2], color=SEC, lw=.8, ls=':')
# NPV panel: plateau band and the 5 % sacrifice
a = ax[0]; a.axvspan(ilr[k2], ilr[-1], color='#eee', zorder=0)
a.text(ilr[k1] + .08, npv.min() + .08*(npv.max()-npv.min()), 'flat NPV\n(≥ 95 %\nof max)', fontsize=8, color='#666')
x0 = 1.55
a.plot([x0, ilr[k1]], [npv[k1]]*2, color=OPT, lw=.6, ls='--'); a.plot([x0, ilr[k2]], [npv[k2]]*2, color=SEC, lw=.6, ls='--')
a.annotate('', xy=(x0, npv[k2]), xytext=(x0, npv[k1]), arrowprops=dict(arrowstyle='->', color=INK, lw=1.5))
a.text(x0 - .07, (npv[k1]+npv[k2])/2, '−5 %\nNPV', ha='right', va='center', fontsize=8.5)
a.annotate('optimum\n(1st best)', xy=(ilr[k1], npv[k1]), xytext=(ilr[k1] + .1, npv[k1] - .3*(npv.max()-npv.min())),
           color=OPT, fontsize=8.5, arrowprops=dict(arrowstyle='->', color=OPT))
a.annotate('2nd best', xy=(ilr[k2], npv[k2]), xytext=(ilr[k2] + .12, npv[k2] - .3*(npv.max()-npv.min())), ha='left',
           color=SEC, fontsize=8.5, arrowprops=dict(arrowstyle='->', color=SEC))
a.set_ylim(npv.min(), npv.max() + .12*(npv.max()-npv.min()))
# IRR panel: gain
a = ax[1]; x = (ilr[k1] + ilr[k2])/2 + .45
a.annotate('', xy=(x, irr[k2]), xytext=(x, irr[k1]), arrowprops=dict(arrowstyle='->', color=SEC, lw=1.5))
a.plot([ilr[k2], x], [irr[k2]]*2, color=SEC, lw=.6, ls='--'); a.plot([ilr[k1], x], [irr[k1]]*2, color=OPT, lw=.6, ls='--')
a.text(x + .07, (irr[k1]+irr[k2])/2, 'higher\nIRR', va='center', fontsize=8.5, color=SEC)
# payback panel: gain
a = ax[2]; x = ilr[k2] - .35
a.annotate('', xy=(x, pb[k2]), xytext=(x, pb[k1]), arrowprops=dict(arrowstyle='->', color=SEC, lw=1.5))
a.plot([x, ilr[k2]], [pb[k2]]*2, color=SEC, lw=.6, ls='--'); a.plot([x, ilr[k1]], [pb[k1]]*2, color=OPT, lw=.6, ls='--')
a.text(x - .07, (pb[k1]+pb[k2])/2, 'shorter\npayback', ha='right', va='center', fontsize=8.5, color=SEC)
a.set_ylim(pb.min() - .4*(pb.max()-pb.min()), pb.max())
h = [plt.Line2D([], [], ls='', marker='o', ms=8, color=c) for c in (OPT, SEC)]
fig.legend(h, ['1st best: optimum (max NPV)', '2nd best: smallest ILR with NPV ≥ 95 % of max'], loc='lower center', ncol=2,
           frameon=False, bbox_to_anchor=(.5, -.03))
fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig('fig_concept_second_best.pdf'); fig.savefig('fig_concept_second_best.png', dpi=160)
