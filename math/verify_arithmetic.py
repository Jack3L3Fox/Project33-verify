"""Arithmetic verification (standalone). Every number is computed here; run: python3 verify_arithmetic.py
Requires: numpy, mpmath.  Checks:
  D1  j at the nine class-number-one CM points from the Eisenstein series (j(rho) = 0, j(i) = 1728); unit counts 4 and 6.
  D2  Lattice sums at tau = i and tau = rho split as (units) zeta(s) L(s, chi).
  D3  Gross-Zagier factorisation of differences of singular moduli against direct j values, all coprime pairs (class numbers 1-3).
  D4  The primes in those differences.
  D5  Maximal quaternion orders ramified at {2, inf} (Hurwitz, 24 units) and {3, inf} (12 units); mass (p - 1)/24.
  D6  Gross lattices at p = 2 and 3: Gram matrices, determinant 4 p^2, representations and Eichler's embedding count.
  D7  E8 as a module over the Hurwitz order: 240 roots, even, unimodular, closed under the order; unit orbits; fixed dimensions in the 248.
"""
CHECKS = []
def check(name, label=''):
    def deco(f): CHECKS.append((name, label, f)); return f
    return deco
def eq(got, want): return dict(got=got, want=want, ok=(got == want))
def near(got, want, tol): return dict(got=got, want=want, ok=abs(got - want) <= tol)

import math, itertools
from fractions import Fraction as F
import numpy as np
import mpmath as mp


# ----------------------------------------------------------------------------- small number theory
def kronecker(a, p):
    """Kronecker symbol (a / p) for a prime p."""
    if p == 2:
        if a % 2 == 0: return 0
        return 1 if a % 8 in (1, 7) else -1
    r = pow(a % p, (p - 1) // 2, p)
    return 0 if a % p == 0 else (1 if r == 1 else -1)

def factor(n):
    n = abs(int(n)); out = {}; p = 2
    while p * p <= n:
        while n % p == 0: out[p] = out.get(p, 0) + 1; n //= p
        p += 1
    if n > 1: out[n] = out.get(n, 0) + 1
    return out

def is_fundamental(d):
    if d % 4 == 1: return all(e == 1 for e in factor(d).values())
    if d % 4 == 0:
        m = d // 4
        return m % 4 in (2, 3) and all(e == 1 for e in factor(m).values())
    return False

def reduced_forms(d):
    """Primitive reduced forms (a, b, c) of discriminant d < 0."""
    out = []; a = 1
    while 3 * a * a <= -d:
        for b in range(-a + 1, a + 1):
            if (b * b - d) % (4 * a): continue
            c = (b * b - d) // (4 * a)
            if c < a or (c == a and b < 0): continue
            if math.gcd(math.gcd(a, abs(b)), c) != 1: continue
            out.append((a, b, c))
        a += 1
    return out

def units(d): return 6 if d == -3 else (4 if d == -4 else 2)

# ----------------------------------------------------------------------------- D1: j from the Eisenstein series
def j_of(tau, digits=70):
    mp.mp.dps = digits
    q = mp.exp(2j * mp.pi * tau)
    N = int(digits * 2.4 / (2 * math.pi * float(mp.im(tau)) / math.log(10))) + 12
    E4 = 1 + 240 * mp.nsum(lambda n: n ** 3 * q ** n / (1 - q ** n), [1, N])
    E6 = 1 - 504 * mp.nsum(lambda n: n ** 5 * q ** n / (1 - q ** n), [1, N])
    return 1728 * E4 ** 3 / (E4 ** 3 - E6 ** 2)

def j_values(d, digits=70):
    return [j_of(mp.mpc(-b, mp.sqrt(-d)) / (2 * a), digits) for (a, b, c) in reduced_forms(d)]

CLASS_ONE = [-3, -4, -7, -8, -11, -19, -43, -67, -163]
J_KNOWN = {-3: 0, -4: 1728, -7: -3375, -8: 8000, -11: -32768, -19: -884736, -43: -884736000, -67: -147197952000, -163: -262537412640768000}
_jcache = {}
def jv(d):
    mp.mp.dps = 70
    if d not in _jcache: _jcache[d] = j_values(d)
    return _jcache[d]

@check('D1 CM: j computed from the Eisenstein series at the nine class-number-one shapes equals the known integers (0 at rho, 1728 at i)', 'exact (known values)')
def _():
    got = {d: jv(d)[0] for d in CLASS_ONE}
    worst = max(float(abs(got[d] - J_KNOWN[d]) / max(1, abs(J_KNOWN[d]))) for d in CLASS_ONE)
    return dict(got='largest relative difference %.1e; each has one reduced form: %s' % (worst, all(len(reduced_forms(d)) == 1 for d in CLASS_ONE)), want='below 1e-40, True', ok=(worst < 1e-40 and all(len(reduced_forms(d)) == 1 for d in CLASS_ONE)))

@check('D1 CM: only the square and the hexagon have extra symmetry: units 4 at d = -4, 6 at d = -3, 2 at every other discriminant down to -200', 'exact')
def _():
    def count_units(d):                       # solutions of x^2 + x y eps + y^2 (eps - d)/4 = 1, the norm form of the ring
        e = d % 2; n = 0
        for x in range(-3, 4):
            for y in range(-3, 4):
                if x * x + e * x * y + (e - d) // 4 * y * y == 1: n += 1
        return n
    ds = [d for d in range(-200, -2) if d % 4 in (0, 1)]
    got = {d: count_units(d) for d in ds}
    return eq(sorted((d, n) for d, n in got.items() if n != 2), [(-4, 4), (-3, 6)])

# ----------------------------------------------------------------------------- D2: the lattice sum splits at a CM shape
@check('D2 CM: at the square the lattice sum is 4 zeta(s) L(s, chi_-4); at the hexagon 6 zeta(s) L(s, chi_-3) (s = 2, direct sum to radius 1500 with tail)', 'exact (checked numerically)')
def _():
    R = 1500; n = np.arange(-R, R + 1, dtype=np.float64); X, Y = np.meshgrid(n, n)
    out = []
    for name, Q, cov, w, chi in (('square', X * X + Y * Y, 1.0, 4, {1: 1, 3: -1}), ('hexagon', X * X + X * Y + Y * Y, math.sqrt(3) / 2, 6, {1: 1, 2: -1})):
        m = (Q > 0) & (Q <= R * R * (0.74 if name == 'hexagon' else 1.0))       # a disc that lies inside the summed box for both forms
        Rc2 = R * R * (0.74 if name == 'hexagon' else 1.0)
        direct = float(np.sum(1.0 / Q[m] ** 2)) + (math.pi / cov) / Rc2         # tail: integral of (area density) r^-4 beyond the disc
        # the counting error of the disc edge enters at order R^-3.3 or smaller; measured against the product below
        mp.mp.dps = 30
        mod = 4 if name == 'square' else 3
        L = mp.nsum(lambda k: sum(c / (mod * k + a) ** 2 for a, c in chi.items()), [0, mp.inf])
        out.append((name, direct, float(w * mp.zeta(2) * L)))
    worst = max(abs(a - b) for _, a, b in out)
    return dict(got='; '.join('%s direct %.7f, product %.7f' % t for t in out), want='agree to 1e-9 (the tail itself is about 2e-6, so a missing tail fails)', ok=worst < 1e-9)

@check('D2 CM, exact form: the number of lattice points of each size n equals (units) x sum over divisors of n of the character, for every n up to 3000, at both shapes', 'exact')
def _():
    top = 3000; R = int(math.sqrt(top)) + 2; n = np.arange(-2 * R, 2 * R + 1); X, Y = np.meshgrid(n, n)
    bad = []
    for name, Q, w, chi in (('square', X * X + Y * Y, 4, lambda k: (0, 1, 0, -1)[k % 4]), ('hexagon', X * X + X * Y + Y * Y, 6, lambda k: (0, 1, -1)[k % 3])):
        cnt = np.bincount(Q[(Q > 0) & (Q <= top)].ravel(), minlength=top + 1)
        for m in range(1, top + 1):
            if cnt[m] != w * sum(chi(dv) for dv in range(1, m + 1) if m % dv == 0): bad.append((name, m))
    return dict(got='%d sizes at each shape, %d disagree %s' % (top, len(bad), bad[:3]), want='%d sizes at each shape, 0 disagree []' % top, ok=not bad)

# ----------------------------------------------------------------------------- D3: Gross-Zagier
def gz_epsilon(l, d1, d2):
    """epsilon on a prime l (Gross-Zagier 1985): (d1/l) if l does not divide d1, else (d2/l)."""
    return kronecker(d1, l) if d1 % l else kronecker(d2, l)

def gz_F(m, d1, d2):
    """F(m) = product over n n' = m of n^epsilon(n')."""
    val = F(1)
    for n in range(1, m + 1):
        if m % n: continue
        e = 1
        for l, k in factor(m // n).items(): e *= gz_epsilon(l, d1, d2) ** k
        val *= F(n) ** e
    return val

def gz_formula(d1, d2):
    """J(d1, d2)^2 by the Gross-Zagier formula (coprime fundamental discriminants)."""
    D = d1 * d2; val = F(1); x = D % 2
    while x * x < D:
        f = gz_F((D - x * x) // 4, d1, d2)
        val *= f if x == 0 else f * f
        x += 2
    return val

def gz_direct(d1, d2):
    """J(d1, d2)^2 from the j values: J = product over classes of (j1 - j2), raised to 4 / (w1 w2)."""
    mp.mp.dps = 70
    prod = mp.mpf(1)
    for a in jv(d1):
        for b in jv(d2): prod *= (a - b)
    return abs(prod) ** (mp.mpf(8) / (units(d1) * units(d2)))

GZ_DISCS = CLASS_ONE + [-15, -20, -24, -35, -40, -23, -31]            # class numbers 1, 2 and 3
def gz_pairs(): return [(a, b) for a, b in itertools.combinations(GZ_DISCS, 2) if math.gcd(a, b) == 1]

@check('D1 The discriminants used: all 16 are fundamental; class numbers are 1 (nine), 2 (five), 3 (two); the nine of class number one are all there are down to -3000', 'exact')
def _():
    hs = sorted(len(reduced_forms(d)) for d in GZ_DISCS)
    ones = [d for d in range(-3000, -2) if is_fundamental(d) and len(reduced_forms(d)) == 1]
    return eq((all(is_fundamental(d) for d in GZ_DISCS), hs, sorted(ones)), (True, [1] * 9 + [2] * 5 + [3] * 2, sorted(CLASS_ONE)))

@check('D3 Gross-Zagier: j(i) - j(rho) = 1728 = 2^6 3^3, and the formula gives J^2 = 12 = (1728)^(1/3) for the pair (-3, -4)', 'exact')
def _():
    jd = int(mp.nint(mp.re(jv(-4)[0] - jv(-3)[0])))                                 # computed from the Eisenstein series
    return eq((jd, factor(jd), gz_formula(-3, -4) ** 3), (1728, {2: 6, 3: 3}, F(jd)))

@check('D3 Gross-Zagier: the formula equals the computed difference of j values for every coprime pair of 16 discriminants (class numbers 1, 2, 3)', 'exact (checked to 40 digits)')
def _():
    bad = []; n = 0
    for a, b in gz_pairs():
        f = gz_formula(a, b); n += 1
        if f.denominator != 1: bad.append((a, b, 'not an integer')); continue
        g = gz_direct(a, b)
        if abs(g - f.numerator) / f.numerator > mp.mpf(10) ** -40: bad.append((a, b, mp.nstr(g, 20), f.numerator))
    return dict(got='%d pairs, %d disagree %s' % (n, len(bad), bad[:3]), want='%d pairs, 0 disagree []' % n, ok=not bad)

@check('D4 The formula side: every prime it produces fails to split in BOTH fields and is at most d1 d2 / 4 (all pairs; follows from the formula, so this tests its algebra)', 'exact')
def _():
    bad = []; n = 0
    for a, b in gz_pairs():
        for p in factor(gz_formula(a, b).numerator):
            n += 1
            if kronecker(a, p) == 1 or kronecker(b, p) == 1 or 4 * p > a * b: bad.append((a, b, p))
    return dict(got='%d primes, %d break the rule %s' % (n, len(bad), bad[:3]), want='%d primes, 0 break the rule []' % n, ok=not bad)

@check('D4 Primes in the differences, from the j values themselves: every prime dividing j1 - j2 for the 35 coprime class-number-one pairs fails to split in both fields and is at most d1 d2 / 4', 'exact')
def _():
    bad = []; n = 0; pairs = 0
    for a, b in itertools.combinations(CLASS_ONE, 2):
        if math.gcd(a, b) != 1: continue
        pairs += 1
        diff = int(mp.nint(mp.re(jv(a)[0]))) - int(mp.nint(mp.re(jv(b)[0])))
        for p in factor(diff):
            n += 1
            if kronecker(a, p) == 1 or kronecker(b, p) == 1 or 4 * p > a * b: bad.append((a, b, p))
    return dict(got='%d pairs, %d primes, %d break the rule %s' % (pairs, n, len(bad), bad[:3]), want='35 pairs, %d primes, 0 break the rule []' % n, ok=(not bad and pairs == 35))

@check('D4 The square and the hexagon both fail to split at the primes 2 and 3; the primes failing to split in both fields are 2, 3 and those that are 11 modulo 12 (11, 23, 47, ...), which are too large to divide 1728', 'exact')
def _():
    both = [p for p in range(2, 100) if all(p % q for q in range(2, p)) and kronecker(-4, p) != 1 and kronecker(-3, p) != 1]
    jd = int(mp.nint(mp.re(jv(-4)[0] - jv(-3)[0])))                                 # from the computed j values, not the table
    return eq((sorted(factor(jd)), both, all(4 * p > 12 for p in both if p > 3)), ([2, 3], [2, 3] + [p for p in range(5, 100) if p % 12 == 11 and all(p % q for q in range(2, p))], True))

# ----------------------------------------------------------------------------- D5: the merged rings (quaternion orders)
class Quat:
    """The quaternion algebra (a, b) over the rationals: i^2 = a, j^2 = b, k = i j."""
    def __init__(self, a, b, basis):
        self.a, self.b = a, b
        self.basis = [tuple(F(x) for x in v) for v in basis]
        M = np.array([[float(x) for x in v] for v in self.basis])
        self._inv = self._rational_inverse(self.basis)
    @staticmethod
    def _rational_inverse(rows):
        n = len(rows); A = [list(r) + [F(int(i == k)) for k in range(n)] for i, r in enumerate(rows)]
        for c in range(n):
            p = next(r for r in range(c, n) if A[r][c] != 0); A[c], A[p] = A[p], A[c]
            piv = A[c][c]; A[c] = [x / piv for x in A[c]]
            for r in range(n):
                if r != c and A[r][c] != 0:
                    f = A[r][c]; A[r] = [x - f * y for x, y in zip(A[r], A[c])]
        return [r[n:] for r in A]
    def mul(self, x, y):
        a, b = self.a, self.b
        return (x[0] * y[0] + a * x[1] * y[1] + b * x[2] * y[2] - a * b * x[3] * y[3],
                x[0] * y[1] + x[1] * y[0] - b * x[2] * y[3] + b * x[3] * y[2],
                x[0] * y[2] + x[2] * y[0] + a * x[1] * y[3] - a * x[3] * y[1],
                x[0] * y[3] + x[3] * y[0] + x[1] * y[2] - x[2] * y[1])
    def conj(self, x): return (x[0], -x[1], -x[2], -x[3])
    def norm(self, x): return x[0] ** 2 - self.a * x[1] ** 2 - self.b * x[2] ** 2 + self.a * self.b * x[3] ** 2
    def pair(self, x, y): return self.mul(x, self.conj(y))[0]                    # <x, y> = tr(x conj(y)) / 2, so <x, x> = norm
    def coords(self, x): return [sum(x[k] * self._inv[k][m] for k in range(4)) for m in range(4)]   # x = sum c_m basis_m
    def has(self, x): return all(c.denominator == 1 for c in self.coords(x))
    def elem(self, c): return tuple(sum(F(c[m]) * self.basis[m][k] for m in range(4)) for k in range(4))
    def closed(self): return all(self.has(self.mul(x, y)) for x in self.basis for y in self.basis) and self.has((F(1), F(0), F(0), F(0)))
    def gram_trace(self): return [[2 * self.pair(x, y) for y in self.basis] for x in self.basis]
    def of_norm(self, N, box=3):
        return [e for e in (self.elem(c) for c in itertools.product(range(-box, box + 1), repeat=4)) if self.norm(e) == N]

def det(M):
    M = [list(map(F, r)) for r in M]; n = len(M); d = F(1)
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None: return F(0)
        if p != c: M[c], M[p] = M[p], M[c]; d = -d
        d *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]; M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return d

H = F(1, 2)
O2 = Quat(-1, -1, [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (H, H, H, H)])            # the Hurwitz order: ramified at 2 and infinity
O3 = Quat(-1, -3, [(1, 0, 0, 0), (0, 1, 0, 0), (H, 0, H, 0), (0, H, 0, H)])            # 1, i, (1 + j)/2, (i + k)/2: ramified at 3 and infinity
ORDERS = {2: O2, 3: O3}

def order_facts(p):
    O = ORDERS[p]; U = O.of_norm(1)
    one = (F(1), F(0), F(0), F(0))
    def order_of(u):
        x = u; n = 1
        while x != one: x = O.mul(x, u); n += 1
        return n
    orders = sorted(set(order_of(u) for u in U))
    return dict(closed=O.closed(), disc=det(O.gram_trace()), units=len(U), element_orders=orders)

def hilbert(a, b, p):
    """Hilbert symbol (a, b)_p for a prime p (p = 0 for the real place)."""
    if p == 0: return -1 if (a < 0 and b < 0) else 1
    def split(n):
        e = 0
        while n % p == 0: n //= p; e += 1
        return e, n
    al, u = split(a); be, v = split(b)
    if p == 2:
        eps = lambda x: ((x - 1) // 2) % 2
        om = lambda x: ((x * x - 1) // 8) % 2
        return (-1) ** ((eps(u) * eps(v) + al * om(v) + be * om(u)) % 2)
    r = (-1) ** ((al * be * ((p - 1) // 2)) % 2)
    if be % 2: r *= kronecker(u, p)
    if al % 2: r *= kronecker(v, p)
    return r

@check('D5 Where the two algebras are ramified: (-1, -1) at 2 and the real place only; (-1, -3) at 3 and the real place only (Hilbert symbols at every prime below 50)', 'exact')
def _():
    P = [0] + [p for p in range(2, 50) if all(p % q for q in range(2, p))]
    return eq(([p for p in P if hilbert(-1, -1, p) == -1], [p for p in P if hilbert(-1, -3, p) == -1]), ([0, 2], [0, 3]))

@check('D5 Merged ring at 2 (Hurwitz order): closed, discriminant 2^2, 24 units, holding a quarter turn (order 4) and a third turn (orders 3 and 6)', 'exact')
def _():
    f = order_facts(2); return eq((f['closed'], f['disc'], f['units'], f['element_orders']), (True, F(4), 24, [1, 2, 3, 4, 6]))

@check('D5 Merged ring at 3: closed, discriminant 3^2, 12 units, holding a quarter turn (order 4) and a third turn (orders 3 and 6)', 'exact')
def _():
    f = order_facts(3); return eq((f['closed'], f['disc'], f['units'], f['element_orders']), (True, F(9), 12, [1, 2, 3, 4, 6]))

@check('D5 Mass: one merged curve at each of 2 and 3: (p - 1)/24 equals 1/(number of units) for p = 2 and p = 3', 'exact (Eichler mass formula, known)')
def _(): return eq([F(p - 1, 24) for p in (2, 3)], [F(1, order_facts(p)['units']) for p in (2, 3)])

# ----------------------------------------------------------------------------- D6: the Gross lattice
def gross_lattice(p):
    """Trace-zero part of Z + 2O with the norm form.  Returns (basis vectors as quaternions, Gram matrix)."""
    O = ORDERS[p]
    # Z + 2O has basis 1, 2 b1, 2 b2, 2 b3 (b0 = 1).  Trace-zero part: 2 b_m - tr(b_m) for m = 1, 2, 3.
    vecs = []
    for m in (1, 2, 3):
        b = O.basis[m]; vecs.append((F(0), 2 * b[1], 2 * b[2], 2 * b[3]))
    G = [[O.pair(x, y) for y in vecs] for x in vecs]
    return vecs, G

def gross_counts(p, top):
    """Number of vectors and of primitive vectors of each norm up to top."""
    vecs, G = gross_lattice(p); Gf = np.array([[float(x) for x in r] for r in G])
    lam = float(np.linalg.eigvalsh(Gf)[0]); B = int(math.sqrt(top / lam)) + 1
    r = np.arange(-B, B + 1); c = np.array(np.meshgrid(r, r, r, indexing='ij')).reshape(3, -1).T
    Gi = np.array([[int(x) for x in row] for row in G], dtype=np.int64)
    N = np.einsum('ni,ij,nj->n', c, Gi, c)
    g = np.gcd(np.gcd(np.abs(c[:, 0]), np.abs(c[:, 1])), np.abs(c[:, 2]))
    allc = np.bincount(N[(N > 0) & (N <= top)], minlength=top + 1)
    prim = np.bincount(N[(N > 0) & (N <= top) & (g == 1)], minlength=top + 1)
    return allc, prim

@check('D6 Gross lattice at 2: Gram [[4,0,2],[0,4,2],[2,2,3]], determinant 4 p^2 = 16; shortest vectors: 8 of norm 3 (hexagon), 6 of norm 4 (square)', 'exact')
def _():
    vecs, G = gross_lattice(2); a, pr = gross_counts(2, 8)
    return eq(([[int(x) for x in r] for r in G], det(G), [int(a[k]) for k in range(1, 5)]), ([[4, 0, 2], [0, 4, 2], [2, 2, 3]], F(16), [0, 0, 8, 6]))

@check('D6 Gross lattice at 3: determinant 4 p^2 = 36; it represents 3 (hexagon) and 4 (square) and nothing below 3', 'exact')
def _():
    vecs, G = gross_lattice(3); a, pr = gross_counts(3, 8)
    return dict(got=(det(G), [int(a[k]) for k in range(1, 5)]), want='(36, [0, 0, >0, >0])', ok=(det(G) == 36 and a[1] == 0 and a[2] == 0 and a[3] > 0 and a[4] > 0))

@check('D6 Gross lattice: it represents D exactly when p fails to split in the field of discriminant -D (all fundamental -D down to -300, p = 2 and 3)', 'exact (theorem, checked)')
def _():
    bad = []; n = 0
    for p in (2, 3):
        a, pr = gross_counts(p, 300)
        for D in range(3, 301):
            if not is_fundamental(-D): continue
            n += 1
            if (pr[D] > 0) != (kronecker(-D, p) != 1): bad.append((p, D, int(pr[D])))
    return dict(got='%d cases, %d break the rule %s' % (n, len(bad), bad[:3]), want='%d cases, 0 break the rule []' % n, ok=not bad)

@check('D6 Gross lattice: primitive vectors of norm D number h(-D) (1 - (-D/p)) (units of the merged ring)/(units of the shape) (all fundamental -D down to -300)', 'exact (Eichler embedding count, checked)')
def _():
    bad = []; n = 0
    for p in (2, 3):
        a, pr = gross_counts(p, 300); U = order_facts(p)['units']
        for D in range(3, 301):
            if not is_fundamental(-D): continue
            n += 1
            want = F(len(reduced_forms(-D)) * (1 - kronecker(-D, p)) * U, units(-D))
            if want != int(pr[D]): bad.append((p, D, int(pr[D]), str(want)))
    return dict(got='%d cases, %d disagree %s' % (n, len(bad), bad[:3]), want='%d cases, 0 disagree []' % n, ok=not bad)

# ----------------------------------------------------------------------------- D7: E8 over the Hurwitz order
def e8_hurwitz():
    """L = {(x, y) in O x O : x - y in (1 + i) O}, norm N(x) + N(y).  Returns (basis pairs, Gram, roots)."""
    O = O2; pi = (F(1), F(1), F(0), F(0)); zero = (F(0),) * 4
    basis = [(u, u) for u in O.basis] + [(O.mul(pi, u), zero) for u in O.basis]
    G = [[O.pair(a[0], b[0]) + O.pair(a[1], b[1]) for b in basis] for a in basis]
    pinv = tuple(x / 2 for x in O.conj(pi))                                       # (1 + i)^-1 = conj / norm
    def inL(x, y): return O.has(x) and O.has(y) and O.has(O.mul(pinv, tuple(s - t for s, t in zip(x, y))))
    small = {N: O.of_norm(N, box=2) for N in (1, 2)}
    roots = [(x, y) for x in small[1] for y in small[1] if inL(x, y)] + [(x, zero) for x in small[2] if inL(x, zero)] + [(zero, y) for y in small[2] if inL(zero, y)]
    return basis, G, roots, inL

@check('D7 E8 over the Hurwitz order: the lattice of pairs agreeing modulo (1 + i) is even, has determinant 1 and 240 vectors of norm 2', 'exact')
def _():
    basis, G, roots, inL = e8_hurwitz()
    even = all((O2.norm(a[0]) + O2.norm(a[1])) % 2 == 0 for a in basis) and all(x.denominator == 1 for r in G for x in r)
    return eq((even, det(G), len(roots), len(set(roots))), (True, F(1), 240, 240))

@check('D7 E8 over the Hurwitz order: the lattice is closed under the order, so it carries the square ring and the hexagon ring at once', 'exact')
def _():
    basis, G, roots, inL = e8_hurwitz()
    return eq(all(inL(O2.mul(u, a[0]), O2.mul(u, a[1])) for u in O2.basis for a in basis), True)

@check('D7 E8 roots: the quarter turn moves them in 60 fours, the third turn in 80 threes, the sixth turn in 40 sixes, the 24 units in 10 sets of 24; none is fixed', 'exact')
def _():
    basis, G, roots, inL = e8_hurwitz(); R = set(roots)
    def orbits(gens):
        seen = set(); sizes = []
        for r in roots:
            if r in seen: continue
            orb = {r}; stack = [r]
            while stack:
                x = stack.pop()
                for g in gens:
                    y = (O2.mul(g, x[0]), O2.mul(g, x[1]))
                    if y not in orb: orb.add(y); stack.append(y)
            assert orb <= R
            seen |= orb; sizes.append(len(orb))
        return sorted(set(sizes)), len(sizes)
    i = (F(0), F(1), F(0), F(0)); w = (-H, H, H, H); mw = tuple(-x for x in w)
    return eq([orbits([i]), orbits([w]), orbits([mw]), orbits([i, w])], [([4], 60), ([3], 80), ([6], 40), ([24], 10)])

def e8_fixed_dimension(g, order):
    """Dimension of the part of the 248 left standing by the turn g (left multiplication on the Hurwitz E8).
    dim = (1/order) * sum over k of trace(g^k on the 248); trace = trace on the 8 of the lattice + (roots fixed by g^k).
    Valid when no power except the identity fixes a root (then the signs of the lift cannot matter) AND the lift to the 248 has the
    same order as the turn. The second condition is not checked in this file; the independent check of 14 Dec built explicit lifts
    and confirmed it, with fixed parts so(16), su(9), so(10) x su(4) and su(5) x su(4) x u(1)."""
    basis, G, roots, inL = e8_hurwitz(); O = O2
    flat = [list(a[0]) + list(a[1]) for a in basis]; inv = Quat._rational_inverse(flat)
    def mat(h):                                   # matrix of v -> h v in the lattice basis
        rows = []
        for a in basis:
            y = list(O.mul(h, a[0])) + list(O.mul(h, a[1]))
            rows.append([sum(y[k] * inv[k][m] for k in range(8)) for m in range(8)])
        return rows
    one = (F(1), F(0), F(0), F(0)); h = one; total = F(0); fixed_any = 0
    for k in range(order):
        tr8 = sum(mat(h)[m][m] for m in range(8))
        nfix = sum(1 for r in roots if (O.mul(h, r[0]), O.mul(h, r[1])) == r)
        if k > 0: fixed_any += nfix
        total += tr8 + nfix
        h = O.mul(g, h)
    assert h == one
    return total / order, fixed_any

@check('D7 Fixed subalgebra dimensions in the 248 of E8 under the unit actions of order 2, 3, 4, 6: 120, 80, 60, 40', 'exact')
def _():
    i = (F(0), F(1), F(0), F(0)); w = (-H, H, H, H); mw = tuple(-x for x in w); m1 = (F(-1), F(0), F(0), F(0))
    got = [e8_fixed_dimension(g, n) for g, n in ((m1, 2), (w, 3), (i, 4), (mw, 6))]
    return eq(got, [(F(120), 0), (F(80), 0), (F(60), 0), (F(40), 0)])

if __name__ == '__main__':
    import time
    n_ok = 0
    for name, label, f in CHECKS:
        t = time.time(); r = f(); n_ok += bool(r['ok'])
        print('%-4s %s  (%.1f s)' % ('ok' if r['ok'] else 'FAIL', name, time.time() - t)); 
        if not r['ok']: print('      got', r['got'], ' want', r['want'])
    print('%d of %d checks pass' % (n_ok, len(CHECKS)))
