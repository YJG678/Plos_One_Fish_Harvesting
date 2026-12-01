"""Closed-form objects for the verifiable example of the manuscript.

Omega = (0,1), chi = 1, u* = 0, g(E,l) = g0*exp(theta*E), mu(E,l) = mu0*exp(phi*E).
All formulas are those of Section "Verifiable example".
"""
import numpy as np
from scipy.optimize import brentq


class Example:
    def __init__(self, g0, theta, mu0, phi, p=1.0):
        self.g0, self.theta, self.mu0, self.phi, self.p = g0, theta, mu0, phi, p

    # coefficients -------------------------------------------------------
    def g(self, E):
        return self.g0 * np.exp(self.theta * E)

    def mu(self, E):
        return self.mu0 * np.exp(self.phi * E)

    # stationary closure ---------------------------------------------------
    def Phi(self, E):
        m, r = self.mu(E), self.mu(E) / self.g(E)
        return self.p / m * (-np.expm1(-r))

    def dPhi(self, E):
        m, r = self.mu(E), self.mu(E) / self.g(E)
        th, ph = self.theta, self.phi
        return self.p / m * (-th * (1 - np.exp(-r)) - (ph - th) * (1 - (1 + r) * np.exp(-r)))

    def gain_split(self, E):
        """Velocity and mortality contributions to Phi'(E) (they add up to Phi')."""
        m, r = self.mu(E), self.mu(E) / self.g(E)
        G_vel = -self.theta * self.p / m * r * np.exp(-r)
        G_mort = -self.phi * self.p / m * (1 - (1 + r) * np.exp(-r))
        return G_vel, G_mort

    def equilibria(self, Emax=12.0, n=120001):
        Es = np.linspace(0.0, Emax, n)
        F = self.Phi(Es) - Es
        idx = np.where(F[:-1] * F[1:] < 0)[0]
        return [brentq(lambda E: self.Phi(E) - E, Es[i], Es[i + 1], xtol=1e-15) for i in idx]

    # renewal kernel at an equilibrium --------------------------------------
    def kernel(self, E):
        """Return dict with tau, m, r and callables kappa, dkappa."""
        g, m = self.g(E), self.mu(E)
        r, tau, p, th, ph = m / g, 1.0 / g, self.p, self.theta, self.phi
        kap = lambda s: p * ((ph - th) * np.exp(-r) - ph * np.exp(-m * s))
        dkap = lambda s: p * ph * m * np.exp(-m * s)
        return dict(g=g, m=m, r=r, tau=tau, kappa=kap, dkappa=dkap,
                    k0=kap(0.0), ktau=kap(tau))

    def calE(self, E):
        """Characteristic transfer function lambda -> calE(lambda) (vectorised, complex)."""
        K = self.kernel(E)
        p, th, ph, r, m, tau = self.p, self.theta, self.phi, K['r'], K['m'], K['tau']

        def f(lam):
            lam = np.asarray(lam, dtype=complex)
            small = np.abs(lam) < 1e-8
            safe = np.where(small, 1.0, lam)
            t1 = np.where(small, tau - lam * tau**2 / 2, (1 - np.exp(-safe * tau)) / safe)
            t2 = (1 - np.exp(-(lam + m) * tau)) / (lam + m)
            return p * (ph - th) * np.exp(-r) * t1 - p * ph * t2
        return f

    def static_dual(self, E, n=20001):
        """Static adjoint representation of Phi'(E) (Proposition 'Static dual representation')."""
        g, m = self.g(E), self.mu(E)
        r = m / g
        l = np.linspace(0, 1, n)
        Q = self.p / g * np.exp(-r * l)
        Psi = (1 - np.exp(-r * (1 - l))) / m
        dPsi = -r * np.exp(-r * (1 - l)) / m
        integrand = Q * (self.theta * g * dPsi - self.phi * m * Psi)
        return np.trapezoid(integrand, l) if hasattr(np, 'trapezoid') else np.trapz(integrand, l)


SCENARIO_A = dict(g0=1.0, theta=-0.5, mu0=0.5, phi=0.5, p=1.0)
SCENARIO_B = dict(g0=1.0, theta=-0.4, mu0=1.22, phi=-1.25, p=1.0)
