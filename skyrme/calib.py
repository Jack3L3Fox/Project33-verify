import sys, numpy as np; import exact_radial as X
from scipy.optimize import fsolve
mpi = 138.0
def F(p):
    o = X.phys(p[0], p[1], mpi); return [o['N'] - 938.9, o['D'] - 1232.0]
for g in ([108, 4.84], [100, 4.5], [120, 5.2]):
    sol = fsolve(F, g, xtol=1e-10); print('start %s -> F_pi %.3f, e %.4f, residuals %s' % (g, *sol, np.round(F(sol), 6)))
Fp, e = sol; o = X.phys(Fp, e, mpi); hb = X.HBARC
print('m %.4f | classical M %.1f MeV | Lambda %.5f MeV^-1 | rms baryon radius %.3f fm' % (o['m'], o['M'], o['Lam'], o['rms']))
for J, nm in ((0.5, 'N'), (1.5, 'Delta')):
    Om = np.sqrt(J * (J + 1)) / o['Lam']; print('%s: rigid rotation rate %.1f MeV vs pion mass 138 -> %s' % (nm, Om, 'LEAKS (above)' if Om > mpi else 'held (below)'))
o2 = X.phys(108, 4.84, mpi); print('control Adkins-Nappi (108, 4.84): N %.1f, Delta %.1f' % (o2['N'], o2['D']))
