"""Equilibrium branches of Scenario B as the mortality-feedback exponent phi varies (Fig 5).
For every equilibrium the rightmost characteristic root omega_0 is computed and certified:
the candidate is the real root of calE(lambda)=1 (dominant when kappa >= 0), and the
argument-principle count on {Re lambda >= omega_0 + 1e-3} is required to be zero."""
import json
import numpy as np
from model import Example
from roots import real_root, count_roots, candidate_roots, newton

base = dict(g0=1.0, theta=-0.4, mu0=1.22, p=1.0)
phis = np.unique(np.round(np.concatenate([np.linspace(-1.30, 0.20, 151), np.linspace(-1.27, -1.24, 61)]), 5))
rows = []
for ph in phis:
    ex = Example(phi=ph, **base)
    for E in ex.equilibria(Emax=60.0, n=600001):
        K = ex.kernel(E); calE = ex.calE(E)
        s = np.linspace(0, K['tau'], 2001)
        kpos = bool(K['kappa'](s).min() >= 0)
        rr = real_root(calE, -10, 10)
        if rr:
            w0 = max(rr)
        else:
            w0 = candidate_roots(calE, -6, 15)[0].real
        c = count_roots(calE, K, w0 + 1e-3)
        rows.append(dict(phi=float(ph), E=E, dPhi=ex.dPhi(E), omega0=w0, kappa_nonneg=kpos,
                         certified=(c['count'] == 0)))
json.dump(rows, open('branches.json', 'w'))
print(len(rows), 'equilibria;', sum(r['certified'] for r in rows), 'certified;',
      sum(r['kappa_nonneg'] for r in rows), 'with kappa>=0')
two = [r['phi'] for r in rows if sum(1 for q in rows if q['phi'] == r['phi']) >= 2]
print('phi range with >=2 equilibria:', min(two), max(two))
# fold location
from scipy.optimize import brentq
def fold_gap(ph):
    ex = Example(phi=ph, **base)
    eq = ex.equilibria(Emax=60.0, n=600001)
    return (max(ex.dPhi(E) for E in eq) - 1.0) if eq else np.nan
from scipy.optimize import fsolve
def fold(z):
    ph, E = z
    ex = Example(phi=ph, **base)
    return [ex.Phi(E) - E, ex.dPhi(E) - 1.0]
phf, Ef = fsolve(fold, [-1.26, 2.05], xtol=1e-14)
exf = Example(phi=phf, **base)
wf = max(real_root(exf.calE(Ef), -5, 5))
print(f'fold: phi={phf:.6f} E={Ef:.6f} omega0 at fold={wf:.2e}')
json.dump(dict(phi=phf, E=Ef, omega0=wf), open('fold.json', 'w'))
print('sample', [(r['phi'], round(r['E'], 4), round(r['dPhi'], 4), round(r['omega0'], 4)) for r in rows if r['phi'] in (-1.25, -1.0, 0.0, 0.2)])
