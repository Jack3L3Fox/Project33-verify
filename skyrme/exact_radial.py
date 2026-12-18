"""(Written by the independent rung-1 checker, 16 Dec 2026; adopted after review: Euler-Lagrange boundary-value solve, exact profile; Lambda formula checked equal to ANW.)
Independent radial hedgehog solver (B=1), Skyrme units: length 2/(eF), energy F/(4e).
E = 4pi int [r^2 f'^2 + 2 s^2 (1+f'^2) + s^4/r^2 + 2 m^2 r^2 (1-cos f)] dr
I_L = int r^2 s^2 (1 + f'^2 + s^2/r^2) dr ;  Lambda_phys = 16pi/(3 e^3 F) * I_L
Spinning (spherical ansatz): minimise 4pi I_M + J(J+1)*3e^4/(8pi I_L)  (units F/(4e)).
EL: delta I_M - kappa delta I_L = 0, kappa = J(J+1) 3 e^4/(32 pi^2 I_L^2) = (2/3) w^2 (w in units eF/2).
"""
import numpy as np
from scipy.integrate import solve_bvp, quad
from scipy.interpolate import CubicSpline

HBARC = 197.3269804

def rhs(r, y, m, kap):
    f, g = y
    s, c = np.sin(f), np.cos(f)
    s2f = 2*s*c
    # from delta I_M : (2r^2+4s^2) f'' = -4r f' -2 s2f f'^2 + 2 s2f + 2 s2f s^2/r^2 + 2 m^2 r^2 s
    # from -kap delta I_L : I_L density L = r^2 s^2 + r^2 s^2 f'^2 + s^4
    #   dL/df' = 2 r^2 s^2 f' ; d/dr = 4 r s^2 f' + 2 r^2 s2f f'^2 + 2 r^2 s^2 f''
    #   dL/df  = r^2 s2f (1+f'^2) + 2 s^2 s2f
    #   EL piece: -kap*(dL/df - d/dr dL/df')
    A = 2*r**2 + 4*s**2 - kap*2*r**2*s**2
    B = (-4*r*g - 2*s2f*g**2 + 2*s2f + 2*s2f*s**2/r**2 + 2*m**2*r**2*s
         - kap*(r**2*s2f*(1+g**2) + 2*s**2*s2f) + kap*(4*r*s**2*g + 2*r**2*s2f*g**2))
    return np.vstack([g, B/A])

def solve(m, kap=0.0, R=None, r0=1e-3, guess=None):
    if R is None:
        R = 60.0 if m == 0 else min(60.0, 12.0 + 12.0/max(m,0.2))
    mu2 = m**2 - kap
    mu = np.sqrt(max(mu2, 0.0))
    def bc(ya, yb):
        # near origin f = pi - a r : f(r0) - pi = r0 f'(r0)
        left = ya[0] - np.pi - r0*ya[1]
        # tail: f ~ k1(mu r) => f'/f = -mu - 2/r + mu/(1+mu r)
        lam = -mu - 2.0/R + mu/(1+mu*R)
        return np.array([left, yb[1] - lam*yb[0]])
    r = np.concatenate([np.geomspace(r0, 1.0, 200)[:-1], np.linspace(1.0, R, 800)])
    if guess is None:
        y0 = np.vstack([4*np.arctan(np.exp(-r)), -4*np.exp(-r)/(1+np.exp(-2*r))])
    else:
        y0 = guess(r)
    sol = solve_bvp(lambda rr, yy: rhs(rr, yy, m, kap), bc, r, y0, tol=1e-7, max_nodes=200000)
    assert sol.status == 0, sol.message
    return sol, r0, R

def integrals(sol, r0, R, m):
    r = np.linspace(r0, R, 400001)
    f, g = sol.sol(r)
    s = np.sin(f)
    eM = r**2*g**2 + 2*s**2*(1+g**2) + s**4/r**2 + 2*m**2*r**2*(1-np.cos(f))
    eL = r**2*s**2*(1+g**2+s**2/r**2)
    bden = -(1/(2*np.pi**2))*s**2*g          # B0 * r^2 ; int 4pi r^2 B0 dr = B
    IM = np.trapezoid(eM, r); IL = np.trapezoid(eL, r)
    B = np.trapezoid(4*np.pi*bden, r)
    r2 = np.trapezoid(4*np.pi*bden*r**2, r)
    return IM, IL, B, r2

def phys(Fpi, e, mpi, J=None, iters=60, verbose=False):
    m = 2*mpi/(e*Fpi)
    Lu = 2*HBARC/(e*Fpi)                 # fm
    sol, r0, R = solve(m)
    IM, IL, B, r2 = integrals(sol, r0, R, m)
    M = Fpi/(4*e)*4*np.pi*IM
    Lam = 16*np.pi/(3*e**3*Fpi)*IL
    out = dict(m=m, E12=4*np.pi*IM/(12*np.pi**2), B=B, M=M, Lam=Lam,
               rms=np.sqrt(r2)*Lu, N=M+3/(8*Lam), D=M+15/(8*Lam))
    if J is not None:
        jj = J*(J+1)
        kap = 0.0
        for it in range(iters):
            prev = sol
            sol, r0, R = solve(m, kap, guess=lambda rr: prev.sol(np.clip(rr, prev.x[0], prev.x[-1])))
            IM, IL, B, r2 = integrals(sol, r0, R, m)
            kn = jj*3*e**4/(32*np.pi**2*IL**2)
            if abs(kn-kap) < 1e-12: kap = kn; break
            kap = 0.5*kap + 0.5*kn
        LamJ = 16*np.pi/(3*e**3*Fpi)*IL
        MJ = Fpi/(4*e)*4*np.pi*IM
        Om = np.sqrt(jj)/LamJ
        out.update(dict(J=J, EJ=MJ+jj/(2*LamJ), MJ=MJ, LamJ=LamJ, rmsJ=np.sqrt(r2)*Lu,
                        Omega=Om, w_sk=Om*2/(e*Fpi), kap=kap, BJ=B))
    return out

if __name__ == "__main__":
    import json, sys
    r = phys(129.0, 5.45, 0.0)  # massless; e irrelevant to E12
    print("massless E/12pi^2 =", r["E12"], "B =", r["B"])
    a = phys(108.0, 4.84, 138.0)
    print("ANW rigid:", {k: round(v, 6) for k, v in a.items()})
    for J in (0.5, 1.5):
        s = phys(108.0, 4.84, 138.0, J=J)
        print("ANW spin J=%s:" % J, {k: round(v, 6) for k, v in s.items()})
