"""Verified localisation of the characteristic roots  calE(lambda) = 1.

Step 1 (a priori bound, proved in the manuscript, Theorem 'renewal', part (iv)):
for Re(lambda) >= sigma every root satisfies |lambda| <= R_sigma, where
    R_sigma = |kappa(0+)| + |kappa(tau-)| e^{-sigma tau} + int_0^tau e^{-sigma s}|kappa'(s)| ds .
Step 2 (argument principle): the number of roots in the rectangle
    [sigma, R_sigma] x [-R_sigma, R_sigma]  (which contains all roots with Re >= sigma)
is the winding number of f = 1 - calE around the rectangle boundary.  The winding
number is accumulated with adaptive refinement: every boundary segment is bisected
until the change of arg f along it is below MAX_DARG, and |f| is required to stay
bounded away from zero on the contour.
Step 3: candidate roots are polished by Newton's method (central-difference derivative);
they only name the roots, completeness is certified by Step 2.
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

MAX_DARG = 0.25  # radians


def R_sigma(K, sigma):
    tau = K['tau']
    integ = quad(lambda s: np.exp(-sigma * s) * abs(K['dkappa'](s)), 0, tau, limit=200)[0]
    return abs(K['k0']) + abs(K['ktau']) * np.exp(-sigma * tau) + integ


def winding_number(f, corners, n0=400, max_depth=40):
    """Winding number of f around the closed polygon with the given corners."""
    total, min_abs, n_eval = 0.0, np.inf, 0
    for a, b in zip(corners, corners[1:] + corners[:1]):
        z = np.linspace(a, b, n0 + 1)
        w = f(z)
        n_eval += len(z)
        min_abs = min(min_abs, np.abs(w).min())
        stack = [(z[i], z[i + 1], w[i], w[i + 1], 0) for i in range(n0)]
        while stack:
            za, zb, wa, wb, d = stack.pop()
            darg = np.angle(wb / wa)
            if abs(darg) > MAX_DARG and d < max_depth:
                zm = 0.5 * (za + zb)
                wm = f(np.array([zm]))[0]
                n_eval += 1
                min_abs = min(min_abs, abs(wm))
                stack += [(za, zm, wa, wm, d + 1), (zm, zb, wm, wb, d + 1)]
            else:
                total += darg
    return total / (2 * np.pi), min_abs, n_eval


def count_roots(calE, K, sigma):
    R = R_sigma(K, sigma)
    f = lambda z: 1.0 - calE(z)
    corners = [complex(sigma, -R), complex(R + 1.0, -R), complex(R + 1.0, R), complex(sigma, R)]
    wn, mn, ne = winding_number(f, corners)
    return dict(sigma=sigma, R=R, winding=wn, count=int(round(wn)), min_abs_f=mn, n_eval=ne)


def newton(calE, z0, tol=1e-14, maxit=60):
    f = lambda z: 1.0 - calE(np.array([z]))[0]
    z = complex(z0)
    for _ in range(maxit):
        h = 1e-7 * max(1.0, abs(z))
        df = (f(z + h) - f(z - h)) / (2 * h)
        dz = f(z) / df
        z -= dz
        if abs(dz) < tol * max(1.0, abs(z)):
            break
    return z, abs(f(z))


def real_root(calE, lo=-20.0, hi=20.0):
    fr = lambda x: 1.0 - calE(np.array([x]))[0].real
    xs = np.linspace(lo, hi, 4001)
    vals = np.array([fr(x) for x in xs])
    idx = np.where(vals[:-1] * vals[1:] < 0)[0]
    return [brentq(fr, xs[i], xs[i + 1], xtol=1e-15) for i in idx]


def candidate_roots(calE, re_min, im_max, nre=30, nim=60):
    """Collect roots by Newton from a grid of starting points (used only to name roots;
    completeness is certified by count_roots)."""
    found = []
    for x in np.linspace(re_min, 1.0, nre):
        for y in np.linspace(0.0, im_max, nim):
            z, res = newton(calE, complex(x, y))
            if res < 1e-11 and z.real >= re_min - 1 and abs(z.imag) <= im_max + 1:
                if all(abs(z - w) > 1e-7 and abs(z - np.conj(w)) > 1e-7 for w in found):
                    found.append(complex(z.real, abs(z.imag)))
    return sorted(found, key=lambda z: -z.real)
