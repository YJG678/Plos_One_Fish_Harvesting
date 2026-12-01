"""Reproduces Table 1 (equilibria, gain identity) and Table 2 (certified root counts)."""
import json
import numpy as np
from model import Example, SCENARIO_A, SCENARIO_B
from roots import count_roots, candidate_roots, newton, real_root, R_sigma
from scipy.integrate import quad

out = {}
for name, pars in [('A', SCENARIO_A), ('B', SCENARIO_B)]:
    ex = Example(**pars)
    for k, E in enumerate(ex.equilibria()):
        K = ex.kernel(E)
        calE = ex.calE(E)
        int_kappa = quad(K['kappa'], 0, K['tau'], epsabs=1e-15, epsrel=1e-14)[0]
        s = np.linspace(0, K['tau'], 20001)
        cands = candidate_roots(calE, re_min=-4.0, im_max=12.0)
        w0 = cands[0]
        w0, res0 = newton(calE, w0)
        second = [z for z in cands if abs(z - w0) > 1e-6][0]
        sig_plus = w0.real + 1e-3                      # just right of omega_0
        sig_mid = 0.5 * (w0.real + second.real)        # between omega_0 and next root
        c_plus = count_roots(calE, K, sig_plus)
        c_mid = count_roots(calE, K, sig_mid)
        c_zero = count_roots(calE, K, 0.0)
        Gv, Gm = ex.gain_split(E)
        key = f'{name}{k+1}'
        out[key] = dict(E=E, r=K['r'], tau=K['tau'], Phi_prime=ex.dPhi(E),
                        E0=calE(np.array([0.0]))[0].real, int_kappa=int_kappa,
                        static_dual=ex.static_dual(E), min_kappa=K['kappa'](s).min(),
                        kappa_tau=K['ktau'], kappa0=K['k0'], G_vel=Gv, G_mort=Gm,
                        omega0=w0.real, omega0_imag=w0.imag, residual=res0,
                        next_roots=[[z.real, z.imag] for z in cands[1:4]],
                        count_plus=c_plus, count_mid=c_mid, count_rhp=c_zero)
        print(f"--- Scenario {key}: E*={E:.6f} tau={K['tau']:.5f} Phi'={ex.dPhi(E):.6f} "
              f"E(0)={out[key]['E0']:.6f} int kappa={int_kappa:.6f} dual={out[key]['static_dual']:.6f}")
        print(f"    G_vel={Gv:.6f} G_mort={Gm:.6f}  min kappa={out[key]['min_kappa']:.4f}")
        print(f"    omega0={w0.real:.6f}{w0.imag:+.2e}i  |1-E|={res0:.1e}; next roots {[f'{z.real:.4f}+-{z.imag:.4f}i' for z in cands[1:4]]}")
        for lab, c in [('Re>=omega0+1e-3', c_plus), ('Re>=mid', c_mid), ('Re>=0', c_zero)]:
            print(f"    {lab:16s} sigma={c['sigma']:+.5f} R={c['R']:.3f} winding={c['winding']:.6f} "
                  f"count={c['count']} min|f|={c['min_abs_f']:.3e} evals={c['n_eval']}")
json.dump(out, open('spectrum_results.json', 'w'), indent=1, default=str)
