"""Engine control: lattice energy of the exact B=1 hedgehog (from exact_radial.py) against the exact radial energy, at two grid spacings and two box sizes. Needs ./sk (gcc -O3 -march=native -fopenmp sk.c -o sk -lm)."""
import sys, math, subprocess, numpy as np; import exact_radial as X
Fpi, e, mpi = 108.26, 4.8427, 138.0; m = 2 * mpi / (e * Fpi)
sol, r0, R = X.solve(m); rg = np.linspace(r0, R, 20000); fg = sol.sol(rg)[0]; IM, IL, B, r2 = X.integrals(sol, r0, R, m); Eex = 4 * math.pi * IM
def hedgehog(N, h, c=(0, 0, 0), Q=np.eye(3)):
    ax = (np.arange(N) - (N - 1) / 2) * h; P = np.stack(np.meshgrid(ax, ax, ax, indexing='ij')) - np.asarray(c)[:, None, None, None]
    r = np.sqrt((P ** 2).sum(0)) + 1e-12; f = np.interp(r, rg, fg, left=np.pi, right=0.0); n = np.tensordot(Q, P / r, axes=1)
    return np.concatenate([np.cos(f)[None], np.sin(f)[None] * n])
def run(phi, N, h, steps, dt, rep, tag):
    phi.astype(np.float64).tofile(tag + '_in.bin')
    p = subprocess.run(['./sk', tag + '_in.bin', tag + '_out.bin', str(N), str(h), str(m), str(steps), str(dt), str(rep)], capture_output=True, text=True); return p.stdout
if __name__ == '__main__':
    print('exact radial energy %.4f Skyrme units' % Eex)
    for h, L in ((0.15, 6.0), (0.12, 6.0), (0.15, 7.5)):  # box half-width 6 needed at the physical pion mass (tail)
        N = int(round(2 * L / h)) + 1; out = run(hedgehog(N, h), N, h, 0, 0.01, 1, 'h%g' % h)
        E0 = float(out.split()[3]); print('h %.2f N %d: lattice energy of the exact hedgehog %.4f (%+.2f%%) | %s' % (h, N, E0, 100 * (E0 / Eex - 1), out.strip()), flush=True)
