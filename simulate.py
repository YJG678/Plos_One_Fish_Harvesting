"""Nonlinear closed-loop simulations for the verifiable example (Fig 6, Table 3).

Because g and mu do not depend on l in the example, all characteristics move with the
same speed g(E(t)).  We use a characteristic (Lagrangian) scheme on a uniform grid of
N cells of width h = 1/N: one time step advances every cohort by exactly one cell, so
dt_n = h / g(E_mid) and transport is exact (no numerical diffusion; jumps of BV data are
preserved).  E_mid is obtained by a predictor-corrector (second order in the coupling).
The cell entering at l0 receives density p/g * exp(-mu*dt/2) (flux p over one step).
Survival is a global factor because mu does not depend on l, so each step costs O(1);
the state is reconstructed in O(N) only at output times.
The discrete equilibrium Q*_h is computed exactly for the scheme so that the measured
deviations are not polluted by the O(h) discretisation offset of the equilibrium.
"""
import numpy as np
from scipy.optimize import brentq


class Simulator:
    def __init__(self, ex, N):
        self.ex, self.N, self.h = ex, N, 1.0 / N
        self.l = (np.arange(N) + 0.5) * self.h

    # discrete stationary state of the scheme -----------------------------
    def Qh(self, E):
        g, m = self.ex.g(E), self.ex.mu(E)
        dt = self.h / g
        k = np.arange(self.N)
        return self.ex.p / g * np.exp(-m * dt / 2) * np.exp(-m * dt * k)

    def Phi_h(self, E):
        return self.h * self.Qh(E).sum()

    def equilibria_h(self, approx):
        return [brentq(lambda E: self.Phi_h(E) - E, a - 0.05, a + 0.05, xtol=1e-15) for a in approx]

    # one run ---------------------------------------------------------------
    def run(self, x0, t_end, n_out=2000, E_stop=None):
        ex, N, h, p = self.ex, self.N, self.h, self.ex.p
        u = np.array(x0, dtype=float)       # ring buffer: u[(head + k) % N] is cell k
        F, head, S = 1.0, 0, u.sum()
        t = 0.0
        t_out = np.linspace(0.0, t_end, n_out + 1)
        j_out = 0
        T, Es, X = [], [], []

        def snapshot():
            return F * np.roll(u, -head)

        while j_out <= n_out:
            E = h * F * S
            if t >= t_out[j_out] - 1e-15:
                T.append(t); Es.append(E); X.append(snapshot()); j_out += 1
                if j_out > n_out:
                    break
            if E_stop is not None and E > E_stop:
                break
            # predictor
            g, m = ex.g(E), ex.mu(E)
            dt = h / g
            last = (head - 1) % N
            x_new = p / g * np.exp(-m * dt / 2)
            S_pred = (S - u[last]) * np.exp(-m * dt) * F + x_new
            E_mid = 0.5 * (E + h * S_pred)
            # corrector step with E_mid
            g, m = ex.g(E_mid), ex.mu(E_mid)
            dt = h / g
            decay = np.exp(-m * dt)
            F *= decay
            x_new = p / g * np.exp(-m * dt / 2)
            S -= u[last]
            u[last] = x_new / F
            S += u[last]
            head = last
            t += dt
            if F < 1e-150:
                u *= F; F = 1.0; S = u.sum()
            if t > t_end + 10:
                break
        return np.array(T), np.array(Es), np.array(X)


def bv_norm(v, h):
    """||v||_{BV} = ||v||_{L1} + total variation (cell-wise piecewise constant)."""
    return h * np.abs(v).sum() + np.abs(np.diff(v)).sum()


def perturbations(l, Q, eps):
    """Three BV perturbations of the equilibrium profile (all keep x0 >= 0 for eps < 1)."""
    return {
        'P1 (step bump)': eps * Q * ((l > 0.25) & (l < 0.5)),
        'P2 (smooth)': eps * Q * np.cos(2 * np.pi * l),
        'P3 (removal of large)': -eps * Q * (l > 0.6),
    }
