"""Fig 5 (branches vs Allee-feedback strength, left-to-right axis) and Fig 6 (nonlinear tests)."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

fam = 'Arial' if any('Arial' in f.name for f in font_manager.fontManager.ttflist) else 'Liberation Sans'
plt.rcParams.update({'font.family': fam, 'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                     'legend.fontsize': 8, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'lines.linewidth': 1.6,
                     'axes.edgecolor': '#555555', 'xtick.color': '#555555', 'ytick.color': '#555555',
                     'grid.color': '#e6e6e6', 'grid.linewidth': 0.6, 'ps.fonttype': 42, 'pdf.fonttype': 42})
BLUE, ORANGE, AQUA, INK, MUTED = '#257de0', '#f47230', '#00b894', '#222222', '#8a8a8a'
OUT = 'figs/'
import os; os.makedirs(OUT, exist_ok=True)


def save(fig, name):
    for ext in ('pdf', 'eps', 'png'):
        fig.savefig(OUT + f'{name}.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5
rows = json.load(open('branches.json'))
fold = json.load(open('fold.json'))
by_phi = {}
for r in rows:
    by_phi.setdefault(r['phi'], []).append(r)
lower, upper = [], []
for ph, rs in sorted(by_phi.items()):
    rs = sorted(rs, key=lambda r: r['E'])
    lower.append(rs[0])
    if len(rs) > 1:
        upper.append(rs[1])
s_fold = -fold['phi']
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
for ax, key, ref, ylab in [(axs[0], 'dPhi', 1.0, r"$\Phi'(E^*)=\mathcal{E}(0)$"),
                           (axs[1], 'omega0', 0.0, r'leading root $\omega_0$')]:
    xl = [-r['phi'] for r in lower]; yl = [r[key] for r in lower]
    xu = [s_fold] + [-r['phi'] for r in upper]; yu = [ref] + [r[key] for r in upper]
    xl = [s_fold] + xl if False else xl
    ax.axhline(ref, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.plot(xl, yl, color=BLUE, ls='-', label='lower equilibrium (stable)', zorder=3)
    ax.plot(sorted(xu), [y for _, y in sorted(zip(xu, yu))], color=ORANGE, ls='--',
            label='upper equilibrium (unstable)', zorder=3)
    ax.plot([s_fold], [ref], 'o', ms=5, color=INK, zorder=4)
    ax.set_xlim(-0.2, 1.32)
    ax.set_xlabel(r'Allee (mortality) feedback strength  $-\phi$')
    ax.set_ylabel(ylab)
    ax.grid(True, axis='y')
    ax.annotate('fold', (s_fold, ref), xytext=(s_fold - 0.32, ref + (0.45 if key == 'dPhi' else 0.5)),
                fontsize=8, color=INK, arrowprops=dict(arrowstyle='-', color=MUTED, lw=0.8))
    ax.axvline(1.25, color='#bbbbbb', lw=0.8, ls=':', zorder=0)
axs[0].set_ylim(0, 3.0); axs[1].set_ylim(-3.6, 1.6)
axs[0].text(1.24, 0.08, 'Scenario B', ha='right', fontsize=7, color=MUTED)
axs[0].legend(loc='upper right', bbox_to_anchor=(1.0, 1.0), frameon=False)
axs[0].set_title('(a) zero-frequency gain', loc='left')
axs[1].set_title('(b) leading characteristic root', loc='left')
fig.tight_layout()
save(fig, 'fig5')

# ---------------------------------------------------------------- Fig 6
sim = json.load(open('simulation_results.json'))
spec = json.load(open('spectrum_results.json'))
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
cols = {'P1 (step bump)': (BLUE, '-'), 'P2 (smooth)': (ORANGE, '--'), 'P3 (removal of large)': (AQUA, ':')}
for ax, key, title in [(axs[0, 0], 'B1', '(a) Scenario B, lower equilibrium'),
                       (axs[0, 1], 'A1', '(b) Scenario A')]:
    om = sim[key]['omega0']
    for name, (c, ls) in cols.items():
        cv = sim[key]['curves'][f'{name}|0.1']
        T = np.array(cv['T']); e = np.array(cv['e']); L1 = np.array(cv['L1'])
        ax.semilogy(T, e, color=c, ls=ls, label=name.split(' ', 1)[1].strip('()') + r': $|E-E^*|$')
        ax.semilogy(T, L1, color=c, ls=ls, lw=0.9, alpha=0.55)
    T = np.array(sim[key]['curves']['P1 (step bump)|0.1']['T'])
    ax.semilogy(T, 0.6 * np.exp(om * T), color=INK, lw=1.0, ls=(0, (1, 2)),
                label=rf'slope $\omega_0={om:.4f}$')
    ax.set_xlabel('time $t$'); ax.set_ylabel(r'deviation / $\|v_0\|_{BV}$')
    ax.set_title(title, loc='left'); ax.grid(True, axis='y')
axs[0, 0].set_ylim(1e-8, 3); axs[0, 1].set_ylim(1e-9, 3)
axs[0, 0].legend(frameon=False, loc='lower left', fontsize=7)
axs[0, 0].text(150, 0.6, r'thin: $\|x-Q^*\|_{L^1}$', fontsize=7, color=MUTED)
# (c) unstable upper equilibrium: two fates
ax = axs[1, 0]
B2 = sim['B2']
for lab, c, ls, txt in [('up', ORANGE, '-', 'perturbed upward: runaway'),
                        ('down', BLUE, '--', 'perturbed downward: lower state')]:
    T = np.array(B2['runs'][lab]['T']); E = np.array(B2['runs'][lab]['E'])
    ax.plot(T, E, color=c, ls=ls, label=txt)
ax.axhline(B2['Eh'], color=MUTED, lw=0.8, ls=(0, (4, 3)))
ax.axhline(B2['lower_Eh'], color=MUTED, lw=0.8, ls=(0, (4, 3)))
ax.text(395, B2['Eh'] + 0.08, r'upper $E^*$ ($\omega_0=+0.0553$)', ha='right', fontsize=7, color=MUTED)
ax.text(395, B2['lower_Eh'] - 0.28, r'lower $E^*$', ha='right', fontsize=7, color=MUTED)
ax.set_xlim(0, 400); ax.set_ylim(1.5, 4.0)
ax.set_xlabel('time $t$'); ax.set_ylabel('output $E(t)$')
ax.set_title('(c) Scenario B, upper equilibrium', loc='left'); ax.legend(frameon=False, loc='upper left')
# (d) quadratic remainder
ax = axs[1, 1]
rem = sim['remainder']
eps = np.array([r['eps'] for r in rem]); q = np.array([r['remainder'] for r in rem])
lin = np.array([r['linear'] for r in rem])
ax.loglog(eps, lin, 'o-', color=BLUE, ms=5, label='linear part (odd in $\\varepsilon$)')
ax.loglog(eps, q, 's--', color=ORANGE, ms=5, label='nonlinear remainder (even in $\\varepsilon$)')
ax.loglog(eps, 0.8 * eps, color=MUTED, lw=0.8, ls=':')
ax.loglog(eps, 1.3 * eps**2, color=MUTED, lw=0.8, ls=':')
ax.text(0.12, 0.8 * 0.12 * 0.62, 'slope 1', fontsize=7, color=MUTED)
ax.text(0.06, 1.3 * 0.06**2 * 1.9, 'slope 2', fontsize=7, color=MUTED)
ax.set_xticks([0.025, 0.05, 0.1, 0.2]); ax.set_xticklabels(['0.025', '0.05', '0.1', '0.2']); ax.minorticks_off()
ax.set_xlabel(r'perturbation size $\varepsilon$')
ax.set_ylabel(r'$\sup_t e^{-\omega_0 t}|\cdot|$')
ax.set_title('(d) quadratic remainder, Scenario B', loc='left'); ax.legend(frameon=False, loc='upper left', fontsize=7)
fig.tight_layout()
save(fig, 'fig6')
print('figures written with font', fam)
