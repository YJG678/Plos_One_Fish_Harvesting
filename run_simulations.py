"""Runs the nonlinear tests reported in Table 3 and Fig 6."""
import json, time
import numpy as np
from model import Example, SCENARIO_A, SCENARIO_B
from simulate import Simulator, bv_norm, perturbations

spec = json.load(open('spectrum_results.json'))
results = {}


def fit_rate(T, y, lo, hi, tmin=0.0, tmax=np.inf):
    mask = (y > lo) & (y < hi) & (T >= tmin) & (T <= tmax)
    if mask.sum() < 20:
        return np.nan
    return np.polyfit(T[mask], np.log(y[mask]), 1)[0]


def stable_case(key, pars, t_end, N, eps_list, fit_window, twin=(0.0, np.inf)):
    ex = Example(**pars)
    sim = Simulator(ex, N)
    Eh = sim.equilibria_h([spec[key]['E']])[0]
    Q = sim.Qh(Eh)
    om = spec[key]['omega0']
    rows, curves = [], {}
    for eps in eps_list:
        for name, v0 in perturbations(sim.l, Q, eps).items():
            T, Es, X = sim.run(Q + v0, t_end)
            e = np.abs(Es - Eh)
            L1 = sim.h * np.abs(X - Q).sum(axis=1)
            BV = np.array([bv_norm(x - Q, sim.h) for x in X])
            a = bv_norm(v0, sim.h)
            lo, hi = fit_window
            rate_e = fit_rate(T, e / a, lo, hi, *twin)
            rate_L1 = fit_rate(T, L1 / a, lo, hi, *twin)
            Mratio = np.max(np.exp(-om * T) * (e + L1) / a)
            rows.append(dict(eps=eps, pert=name, a=a, rate_e=rate_e, rate_L1=rate_L1,
                             M=Mratio, BVmax_over_a=BV.max() / a, BVend_over_a=BV[-1] / a))
            curves[f'{name}|{eps}'] = dict(T=T.tolist(), e=(e / a).tolist(), L1=(L1 / a).tolist(),
                                          BV=(BV / a).tolist())
            print(f'{key} N={N} eps={eps:g} {name:22s} a={a:.3e} rate_e={rate_e:+.5f} '
                  f'rate_L1={rate_L1:+.5f} (omega0={om:+.5f}) M={Mratio:.3f} max BV/a={BV.max()/a:.3f}')
    return dict(Eh=Eh, omega0=om, rows=rows, curves=curves)


t0 = time.time()
# Scenario B, lower (stable) equilibrium: well-separated real dominant root
results['B1'] = stable_case('B1', SCENARIO_B, 260.0, 4000, [1e-2, 1e-1], (1e-9, 1e-2))
# grid-convergence check of the measured rate
results['B1_N2000'] = stable_case('B1', SCENARIO_B, 260.0, 2000, [1e-2], (1e-9, 1e-2))
# Scenario A: fast decay, competing complex pair
results['A1'] = stable_case('A1', SCENARIO_A, 9.0, 4000, [1e-2, 1e-1], (1e-13, 1.0), twin=(4.0, 9.0))

# quadratic remainder: symmetric differences isolate the O(eps^2) part of the response
ex = Example(**SCENARIO_B); sim = Simulator(ex, 4000)
Eh = sim.equilibria_h([spec['B1']['E']])[0]; Q = sim.Qh(Eh); om = spec['B1']['omega0']
quad_rows = []
for eps in [0.2, 0.1, 0.05, 0.025]:
    v = perturbations(sim.l, Q, 1.0)['P1 (step bump)']
    Tp, Ep, _ = sim.run(Q + eps * v, 120.0)
    Tm, Em, _ = sim.run(Q - eps * v, 120.0)
    n = min(len(Ep), len(Em))
    q = 0.5 * (Ep[:n] + Em[:n] - 2 * Eh)        # even part = nonlinear remainder
    lin = 0.5 * (Ep[:n] - Em[:n])               # odd part = linear response + O(eps^3)
    qn = np.max(np.exp(-om * Tp[:n]) * np.abs(q))
    ln = np.max(np.exp(-om * Tp[:n]) * np.abs(lin))
    quad_rows.append(dict(eps=eps, remainder=qn, linear=ln, ratio_rem_eps2=qn / eps**2, ratio_lin_eps=ln / eps))
    print(f'remainder test eps={eps}: sup e^(-w t)|even part|={qn:.3e} (/eps^2={qn/eps**2:.4f}); '
          f'sup e^(-w t)|odd part|={ln:.3e} (/eps={ln/eps:.4f})')
results['remainder'] = quad_rows

# Scenario B, upper (unstable) equilibrium: growth at rate omega0 > 0 and the two fates
sim = Simulator(ex, 4000)
Eh2 = sim.equilibria_h([spec['B2']['E']])[0]; Q2 = sim.Qh(Eh2)
up = {}
for sgn, lab in [(+1, 'up'), (-1, 'down')]:
    v0 = sgn * 1e-4 * Q2 * ((sim.l > 0.25) & (sim.l < 0.5))
    T, Es, X = sim.run(Q2 + v0, 400.0, n_out=4000, E_stop=6.0)
    e = np.abs(Es - Eh2)
    rate = fit_rate(T, e, 3e-6, 3e-3)
    up[lab] = dict(T=T.tolist(), E=Es.tolist(), rate=rate)
    print(f'B2 {lab}: growth rate {rate:+.5f} (omega0={spec["B2"]["omega0"]:+.5f}); final E={Es[-1]:.4f} at t={T[-1]:.1f}')
results['B2'] = dict(Eh=Eh2, lower_Eh=Eh, omega0=spec['B2']['omega0'], runs=up)
json.dump(results, open('simulation_results.json', 'w'))
print(f'total {time.time()-t0:.0f}s')
