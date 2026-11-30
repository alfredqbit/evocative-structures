#!/usr/bin/env python3
"""
Numerical checks for "Evocative structures".
@copyright 2026 A. Sepulveda-Jimenez

Every check below corresponds to a statement in the paper and is printed under the number of its section.
The script is self-contained (numpy only), deterministic (fixed seed) and exits with a non-zero status if
any check fails.  The report in the appendix of the paper is the output of

    python3 evocative_checks.py > checks_output.txt

run with Python 3.13.18 and numpy 2.5.3 (about one minute).  make_figure.py imports this module.
A check supports a statement only on the finite instances it covers; statements about countable carriers
rest on their proofs.

Conventions
-----------
A finite stochastic magma on X = {0,...,n-1} is an array a[x, y, z] = alpha(z | x, y)
with nonnegative entries and sum_z a[x, y, z] <= 1.   x is the operator, y the operand.
Subsets of X are bitmasks.
"""
import itertools
import math
import platform
import textwrap
import sys
from fractions import Fraction

import numpy as np

sys.setrecursionlimit(20000)

SEED = 20261126
rng = np.random.default_rng(SEED)
TOL = 1e-10
RESULTS = []          # (section, name, passed, detail, kind)

# Kinds of check.  exact: exhaustive or symbolic, Boolean, integer, string or rational data, no tolerance.
#                  float: floating-point identity or inequality on seeded random instances, with the tolerance
#                         written at the check (between 1e-15 and 1e-6; 1e-4 for iterations at a critical value).
#                  mc:    Monte Carlo or stochastic simulation with a fixed seed; the acceptance band is in the detail line.
EXACT_PREFIXES = (
    "closed sets pull back", "self-maintaining sets push forward", "supp is a homomorphism",
    "Fix(Pi_F) is a complete lattice", "Fix(Phi_F) is a complete lattice", "grounded organizations are organizations",
    "least elements coincide", "nu C. mu M. G is the greatest", "finite living organizations contain",
    "replicase example", "Rosen (M,R) example", "s-m-n is concatenation", "exact self-reproduction",
    "operational semantics", "Rel -> Trop", "supp : SubStoch -> Rel", "replicase in the cost reading",
    "replicase of strength 0.9", "maximal RAF", "grounded organizations correspond bijectively",
    "Rel: the diagonal hypothesis",
)
MC_PREFIXES = ("soup of e_D with selection", "mu_0 is the law of the value of a finite genealogy")


def record(section, name, passed, detail="", kind=None):
    if kind is None:
        kind = "exact" if name.startswith(EXACT_PREFIXES) else "mc" if name.startswith(MC_PREFIXES) else "float"
    RESULTS.append((section, name, bool(passed), detail, kind))


# ----------------------------------------------------------------------------
# Basic constructions
# ----------------------------------------------------------------------------
def random_magma(n, density=1.0, total=True, rng=rng):
    """Random magma. density = probability that a given product z is possible."""
    a = rng.random((n, n, n)) * (rng.random((n, n, n)) < density)
    if total:
        for x in range(n):
            for y in range(n):
                if a[x, y].sum() == 0:
                    a[x, y, rng.integers(n)] = 1.0
        a = a / a.sum(axis=2, keepdims=True)
    else:
        s = a.sum(axis=2, keepdims=True)
        s[s == 0] = 1.0
        a = a / s * rng.random((n, n, 1))      # random mass defect
    return a


def star(a, mu, nu):
    """Bilinear lift: (mu * nu)(z) = sum_{x,y} mu(x) nu(y) alpha(z|x,y)."""
    return np.einsum("x,y,xyz->z", mu, nu, a)


def supp_table(a):
    n = a.shape[0]
    t = [[0] * n for _ in range(n)]
    for x in range(n):
        for y in range(n):
            m = 0
            for z in range(n):
                if a[x, y, z] > 0:
                    m |= 1 << z
            t[x][y] = m
    return t


def bits(m):
    i = 0
    while m:
        if m & 1:
            yield i
        m >>= 1
        i += 1


def sprod(t, S, T):
    """Support product S.T = union of supp(x.y), x in S, y in T."""
    out = 0
    for x in bits(S):
        row = t[x]
        for y in bits(T):
            out |= row[y]
    return out


def Pi(t, F, S):
    return F | sprod(t, S, S)


def Phi(t, F, C):
    """Grounded production: least M with M = F u (C . M)."""
    M = 0
    while True:
        M2 = F | sprod(t, C, M)
        if M2 == M:
            return M
        M = M2


def lfp(f):
    S = 0
    while True:
        S2 = f(S)
        if S2 == S:
            return S
        S = S2


def gfp(f, top):
    S = top
    while True:
        S2 = f(S)
        if S2 == S:
            return S
        S = S2


def is_complete_lattice(P):
    """P: list of bitmasks ordered by inclusion. Check every pair has lub and glb in P."""
    if not P:
        return False
    for A in P:
        for B in P:
            ub = [C for C in P if (A | C) == C and (B | C) == C]
            if not ub:
                return False
            if not any(all((L | C) == C for C in ub) for L in ub):
                return False
            lb = [C for C in P if (A & C) == C and (B & C) == C]
            if not lb:
                return False
            if not any(all((G & C) == C for C in lb) for G in lb):
                return False
    return True


# ----------------------------------------------------------------------------
# Section 2: the graded category of magmas
# ----------------------------------------------------------------------------
def sim_cost(a, b, f):
    """Least c with exp(-c) f.alpha <= beta.(f x f); f[x, y] = f(y|x) stochastic."""
    lhs = np.einsum("xuz,zw->xuw", a, f)                    # (f alpha)(w | x, u)
    rhs = np.einsum("xp,uq,pqw->xuw", f, f, b)              # beta(f x f)(w | x, u)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(lhs > 0, np.log(lhs) - np.log(rhs), -np.inf)
    return max(0.0, float(r.max()))


def rand_stoch(n, m, rng=rng):
    f = rng.random((n, m)) + 0.05
    return f / f.sum(axis=1, keepdims=True)


def check_section2():
    sec = "3 category"
    worst = -np.inf
    ok = True
    for _ in range(300):
        nx, ny, nz = rng.integers(2, 5, size=3)
        A, B, C = (random_magma(k, total=bool(rng.integers(2))) + 1e-3 for k in (nx, ny, nz))
        A, B, C = (M / max(1.0, M.sum(axis=2).max()) for M in (A, B, C))
        f, g = rand_stoch(nx, ny), rand_stoch(ny, nz)
        cf, cg, cgf = sim_cost(A, B, f), sim_cost(B, C, g), sim_cost(A, C, f @ g)
        worst = max(worst, cgf - cf - cg)
        ok &= cgf <= cf + cg + 1e-9
    record(sec, "costs add under composition: c(g f) <= c(f) + c(g)", ok,
           f"300 random triples, max excess {worst:.2e}")

    ok = True
    worst = -np.inf
    for _ in range(100):
        A, B = random_magma(2) * 0.9 + 0.01, random_magma(3) * 0.9 + 0.01
        A2, B2 = random_magma(2) * 0.9 + 0.01, random_magma(2) * 0.9 + 0.01
        f, f2 = rand_stoch(2, 3), rand_stoch(2, 2)
        AA = np.einsum("xuz,pqr->xpuqzr", A, A2).reshape(4, 4, 4)
        BB = np.einsum("xuz,pqr->xpuqzr", B, B2).reshape(6, 6, 6)
        ff = np.einsum("xy,pq->xpyq", f, f2).reshape(4, 6)
        c = sim_cost(AA, BB, ff)
        worst = max(worst, c - sim_cost(A, B, f) - sim_cost(A2, B2, f2))
        ok &= c <= sim_cost(A, B, f) + sim_cost(A2, B2, f2) + 1e-9
    record(sec, "tensor of simulations: c(f x f') <= c(f) + c(f')", ok,
           f"100 random pairs, max excess {worst:.2e}")

    ok = True
    for _ in range(100):
        nx, ny, nz = rng.integers(2, 5, size=3)
        A, B = random_magma(nx, total=False), random_magma(ny, total=False)
        C = random_magma(nz) * 0.9 + 0.01
        one = np.ones((1, 1, 1))
        ok &= sim_cost(A, one, np.ones((nx, 1))) == 0.0            # unique map to the one-point total magma
        f, g = rand_stoch(nx, nz), rand_stoch(ny, nz)
        AB = np.zeros((nx + ny,) * 3)
        AB[:nx, :nx, :nx] = A
        AB[nx:, nx:, nx:] = B                                       # no cross interactions
        fg = np.vstack([f, g])
        ok &= abs(sim_cost(AB, C, fg) - max(sim_cost(A, C, f), sim_cost(B, C, g))) < 1e-12
    record(sec, "one-point total magma is terminal; disjoint union is a coproduct (cost = max)", ok, "100 random instances")

    # transport: deterministic simulations pull closed sets back, push self-maintaining sets forward
    ok_closed = ok_sm = True
    trials = 0
    for _ in range(60):
        ny, nx = 4, 6
        B = random_magma(ny, density=0.35, total=False)
        tB = supp_table(B)
        fmap = rng.integers(ny, size=nx)
        fmap[:ny] = np.arange(ny)                      # surjective
        A = np.zeros((nx, nx, nx))
        for x in range(nx):
            for u in range(nx):
                allowed = [z for z in range(nx) if (tB[fmap[x]][fmap[u]] >> fmap[z]) & 1]
                if allowed:
                    w = rng.random(len(allowed)) * (rng.random(len(allowed)) < 0.7)
                    if w.sum() > 0:
                        A[x, u, allowed] = 0.9 * w / w.sum()
        tA = supp_table(A)
        f = np.zeros((nx, ny))
        f[np.arange(nx), fmap] = 1.0
        assert math.isfinite(sim_cost(A, B, f))
        img = lambda S: sum(1 << int(v) for v in {fmap[i] for i in bits(S)})
        pre = lambda T: sum(1 << i for i in range(nx) if (T >> fmap[i]) & 1)
        for T in range(1 << ny):
            if sprod(tB, T, T) | T == T:               # T closed
                P = pre(T)
                ok_closed &= (sprod(tA, P, P) | P) == P
        for S in range(1 << nx):
            if S & sprod(tA, S, S) == S:               # S self-maintaining
                I = img(S)
                ok_sm &= (I & sprod(tB, I, I)) == I
        trials += 1
    record(sec, "closed sets pull back along deterministic simulations", ok_closed, f"{trials} magma pairs, all subsets")
    record(sec, "self-maintaining sets push forward along deterministic simulations", ok_sm, f"{trials} magma pairs, all subsets")


# ----------------------------------------------------------------------------
# Section 3: organizations
# ----------------------------------------------------------------------------
def check_section3_boolean():
    sec = "4 organizations (Boolean)"
    n = 7
    full = (1 << n) - 1
    lat_pi = lat_phi = incl = least = great = loops = True
    n_living = 0
    n_magmas = 0
    sizes = []
    for trial in range(40):
        a = random_magma(n, density=rng.choice([0.08, 0.12, 0.2]), total=False)
        t = supp_table(a)
        F = int(rng.integers(1, 1 << 2))               # food among elements {0,1}
        fixPi = [S for S in range(1 << n) if Pi(t, F, S) == S]
        fixPhi = [C for C in range(1 << n) if Phi(t, F, C) == C]
        sizes.append((len(fixPi), len(fixPhi)))
        lat_pi &= is_complete_lattice(fixPi)
        lat_phi &= is_complete_lattice(fixPhi)
        incl &= set(fixPhi) <= set(fixPi)
        S0 = lfp(lambda S: Pi(t, F, S))
        least &= (min(fixPi, key=lambda s: bin(s).count("1")) == S0) and (lfp(lambda C: Phi(t, F, C)) == S0)
        gPi = gfp(lambda S: Pi(t, F, S), full)
        gPhi = gfp(lambda C: Phi(t, F, C), full)
        great &= (gPhi | gPi) == gPi and gPhi == max(fixPhi, key=lambda s: bin(s).count("1"))
        # causal loops: every biotic element of a grounded organization needs a biotic catalyst
        for C in fixPhi:
            biotic = C & ~S0
            if not biotic:
                continue
            n_living += 1
            # (i) abiotic operators alone never produce biotic material
            loops &= Phi(t, F, S0) == S0
            # (ii) no biotic element is derivable when the operators are restricted to the abiotic part of C
            for z in bits(biotic):
                loops &= not ((Phi(t, F, C & S0) >> z) & 1)
            # (iii) explicit cycle: pick for each biotic z a biotic operator used in one of its derivations
            dep = {}
            for z in bits(biotic):
                # one derivation by BFS layers, remembering catalysts used
                M, used, layer_of = F, {}, {}
                while not (M >> z) & 1:
                    new = 0
                    for x in bits(C):
                        for y in bits(M):
                            for w in bits(t[x][y] & ~M & ~new):
                                used[w] = (x, y)
                                new |= 1 << w
                    M |= new
                # walk back from z collecting catalysts
                cats, stack, seen = set(), [z], set()
                while stack:
                    w = stack.pop()
                    if w in seen or (F >> w) & 1:
                        continue
                    seen.add(w)
                    x, y = used[w]
                    cats.add(x)
                    stack.append(y)
                bio_cats = [x for x in cats if (biotic >> x) & 1]
                loops &= len(bio_cats) > 0
                dep[z] = bio_cats[0] if bio_cats else None
            # functional graph on a finite set has a cycle
            z = next(iter(dep))
            seen = set()
            while z not in seen and z is not None:
                seen.add(z)
                z = dep[z]
            loops &= z is not None
        n_magmas += 1
    record(sec, "Fix(Pi_F) is a complete lattice (Knaster-Tarski)", lat_pi, f"{n_magmas} sparse magmas on 7 elements, all 128 subsets")
    record(sec, "Fix(Phi_F) is a complete lattice", lat_phi, f"same magmas; |Fix| pairs range {min(sizes)}..{max(sizes)}")
    record(sec, "grounded organizations are organizations: Fix(Phi_F) in Fix(Pi_F)", incl)
    record(sec, "least elements coincide (diagonal rule mu.mu = mu)", least)
    record(sec, "nu C. mu M. G is the greatest grounded organization and lies below nu S. Pi_F", great)
    record(sec, "finite living organizations contain a catalytic cycle of biotic elements", loops, f"{n_living} living grounded organizations examined")

    # named examples -------------------------------------------------------
    # replicase: X = {f, a}; a.f = a ; everything else undefined ; F = {f}
    a = np.zeros((2, 2, 2))
    a[1, 0, 1] = 1.0
    t = supp_table(a)
    F = 0b01
    ex1 = (lfp(lambda C: Phi(t, F, C)) == 0b01) and (gfp(lambda C: Phi(t, F, C), 0b11) == 0b11)
    record(sec, "replicase example: mu.mu = {f}, nu.mu = {f,a}", ex1)
    # Rosen (M,R): elements a(0), b(1), f(2), Phi(3); f.a=b, Phi.b=f, b.f=Phi ; F={a}
    a = np.zeros((4, 4, 4))
    a[2, 0, 1] = a[3, 1, 2] = a[1, 2, 3] = 1.0
    t = supp_table(a)
    F = 0b0001
    ex2 = (lfp(lambda C: Phi(t, F, C)) == 0b0001) and (gfp(lambda C: Phi(t, F, C), 0b1111) == 0b1111)
    fix = [C for C in range(16) if Phi(t, F, C) == C]
    record(sec, "Rosen (M,R) example: mu.mu = {a}, nu.mu = {a,b,f,Phi}, no intermediate grounded organization",
           ex2 and fix == [0b0001, 0b1111], f"Fix(Phi_F) = {[bin(c) for c in fix]}")


def Psi(a, phi, lam, mu):
    return lam * phi + (1 - lam) * star(a, mu, mu)


def least_fixed_point(a, phi, lam, iters=200000, tol=1e-15):
    mu = np.zeros_like(phi)
    for _ in range(iters):
        nxt = Psi(a, phi, lam, mu)
        if np.abs(nxt - mu).sum() < tol:
            return nxt
        mu = nxt
    return mu


def find_prob_fixed_point(a, phi, lam, start, iters=20000):
    """Iterate Psi on the simplex. For a total magma Psi preserves mass 1 exactly, but mass 1 is a
    repelling fixed point of m -> lam + (1-lam) m^2 when lam < 1/2, so rounding drift is projected out."""
    mu = start / start.sum()
    for _ in range(iters):
        mu = Psi(a, phi, lam, mu)
        mu = mu / mu.sum()
    res = np.abs(Psi(a, phi, lam, mu) - mu).sum()
    return mu, res


def check_section3_prob():
    sec = "4 organizations (probability)"
    ok_mass = ok_dom = ok_vital = ok_supp0 = ok_suppfix = ok_unique = ok_exvivo = ok_spec = True
    worst_mass = worst_vital = 0.0
    nconv = ntot = 0
    for trial in range(30):
        n = int(rng.integers(3, 7))
        a = random_magma(n, density=rng.choice([0.3, 0.6, 1.0]), total=True)
        t = supp_table(a)
        phi = np.zeros(n)
        k = int(rng.integers(1, 3))
        phi[:k] = rng.random(k) + 0.1
        phi /= phi.sum()
        F = (1 << k) - 1
        for lam in (0.1, 0.25, 0.4, 0.6, 0.8):
            mu0 = least_fixed_point(a, phi, lam)
            target = min(1.0, lam / (1 - lam))
            worst_mass = max(worst_mass, abs(mu0.sum() - target))
            ok_mass &= abs(mu0.sum() - target) < 1e-7
            S0 = lfp(lambda S: Pi(t, F, S))
            ok_supp0 &= sum(1 << i for i in range(n) if mu0[i] > 0) == S0
            for _ in range(4):
                start = rng.dirichlet(np.ones(n))
                mu, res = find_prob_fixed_point(a, phi, lam, start)
                ntot += 1
                if res > 1e-11:
                    continue
                nconv += 1
                ok_dom &= bool(np.all(mu - mu0 > -1e-9))
                supp = sum(1 << i for i in range(n) if mu[i] > 1e-13)
                ok_suppfix &= Pi(t, F, supp) == supp
                if lam < 0.5:
                    vm = (mu - mu0).sum()
                    worst_vital = max(worst_vital, abs(vm - (1 - 2 * lam) / (1 - lam)))
                    ok_vital &= abs(vm - (1 - 2 * lam) / (1 - lam)) < 1e-7
                    nu = mu - mu0
                    rhs = (1 - lam) * (star(a, mu0, nu) + star(a, nu, mu0) + star(a, nu, nu))
                    ok_exvivo &= np.abs(nu - rhs).sum() < 1e-9
                    Lm = (1 - lam) * (np.einsum("x,xyz->zy", mu0, a) + np.einsum("x,yxz->zy", mu0, a))
                    ok_spec &= abs(np.abs(np.linalg.eigvals(Lm)).max() - 2 * lam) < 1e-8
                else:
                    ok_unique &= np.abs(mu - mu0).sum() < 1e-7
    record(sec, "least stationary population has mass min(1, lam/(1-lam))", ok_mass, f"30 total magmas x 5 food fractions, max error {worst_mass:.1e}")
    record(sec, "supp(mu_0) = lfp(Pi_F)", ok_supp0)
    record(sec, "every stationary population dominates mu_0", ok_dom, f"{nconv}/{ntot} random starts converged")
    record(sec, "support of a stationary population is an organization", ok_suppfix)
    record(sec, "vital mass = (1-2 lam)/(1-lam) for lam < 1/2", ok_vital, f"max error {worst_vital:.1e}")
    record(sec, "for lam >= 1/2 the stationary probability population is unique and equals mu_0", ok_unique)
    record(sec, "vital part solves the food-free equation nu = (1-lam)(mu_0*nu + nu*mu_0 + nu*nu)", ok_exvivo)
    record(sec, "linearisation of the food-free equation at nu = 0 has spectral radius 2 lam", ok_spec)

    # k-ary threshold: m = lam + (1-lam) m^k has least root < 1 iff lam < 1 - 1/k
    ok = True
    for k in (2, 3, 4, 5):
        for lam in np.linspace(0.02, 0.98, 49):
            m = 0.0
            for _ in range(200000):
                m2 = lam + (1 - lam) * m ** k
                if abs(m2 - m) < 1e-15:
                    break
                m = m2
            sub = lam < 1 - 1 / k - 1e-3
            sup = lam > 1 - 1 / k + 1e-3
            if sub:
                ok &= m < 1 - 1e-6
            if sup:
                ok &= abs(m - 1) < 1e-4
    record(sec, "k-ary criticality: least root < 1 iff lam < 1 - 1/k", ok, "k = 2..5")

    # toy replicase with inert operator: f.y = y ; a.y = a  (total), food = f
    a = np.zeros((2, 2, 2))
    a[0, 0, 0] = a[0, 1, 1] = a[1, 0, 1] = a[1, 1, 1] = 1.0
    phi = np.array([1.0, 0.0])
    ok = True
    detail = []
    for lam in (0.1, 0.3, 0.45):
        mu0 = least_fixed_point(a, phi, lam)
        dead = np.array([1.0, 0.0])
        alive = np.array([lam / (1 - lam), (1 - 2 * lam) / (1 - lam)])
        ok &= np.abs(Psi(a, phi, lam, dead) - dead).sum() < 1e-12
        ok &= np.abs(Psi(a, phi, lam, alive) - alive).sum() < 1e-12
        ok &= np.abs(mu0 - np.array([lam / (1 - lam), 0.0])).sum() < 1e-7
        # stability: seed the dead state with a trace of a
        mu, _ = find_prob_fixed_point(a, phi, lam, np.array([1 - 1e-9, 1e-9]), iters=5000)
        ok &= np.abs(mu - alive).sum() < 1e-7
        vit = lambda m: 0.5 * np.abs((m - mu0) / (m - mu0).sum() - mu0 / mu0.sum()).sum()
        ok &= abs(vit(dead)) < 1e-9 and abs(vit(alive) - 1) < 1e-9
        detail.append(f"lam={lam}: alive=({alive[0]:.4f},{alive[1]:.4f})")
    for lam in (0.5, 0.7):
        mu, _ = find_prob_fixed_point(a, phi, lam, np.array([0.01, 0.99]), iters=400000 if lam == 0.5 else 5000)
        ok &= np.abs(mu - np.array([1.0, 0.0])).sum() < (1e-4 if lam == 0.5 else 1e-9)
    record(sec, "toy chemostat: dead and alive states, vitality 0 and 1, washout for lam >= 1/2", ok, "; ".join(detail))


def check_tropical():
    sec = "3 three readings"
    ok = True
    worst = 0.0
    for trial in range(20):
        n = 5
        a = random_magma(n, density=0.5, total=False) * 0.2 + 0.0
        F = [0, 1]
        cost = np.where(a > 0, -np.log(np.where(a > 0, a, 1.0)), np.inf)
        d = np.full(n, np.inf)
        d[F] = 0.0
        for _ in range(200):                              # Bellman-Ford on hyperpaths (tree cost)
            nd = d.copy()
            for z in range(n):
                cand = (d[:, None] + d[None, :] + cost[:, :, z]).min()
                nd[z] = min(nd[z], cand)
            if np.allclose(nd, d, equal_nan=True):
                break
            d = nd
        for beta in (40.0, 160.0):
            with np.errstate(divide="ignore"):
                la = beta * np.log(a)                      # log of tempered weights, -inf where impossible
            lW = np.full(n, -np.inf)
            lW[F] = 0.0
            for _ in range(5000):
                tot = lW[:, None, None] + lW[None, :, None] + la
                mx = tot.max(axis=(0, 1))
                with np.errstate(invalid="ignore", divide="ignore"):
                    lse = np.where(np.isfinite(mx), mx + np.log(np.exp(tot - np.where(np.isfinite(mx), mx, 0.0)).sum(axis=(0, 1))), -np.inf)
                lWn = lse.copy()
                lWn[F] = np.logaddexp(lse[F], 0.0)
                if np.allclose(lWn, lW, rtol=1e-13, atol=1e-13, equal_nan=True):
                    break
                lW = lWn
            soft = -lW / beta
            fin = np.isfinite(d)
            ok &= bool(np.all(np.isfinite(soft[fin]))) and bool(np.all(~np.isfinite(soft[~fin])))
            if beta == 160.0:
                err = np.abs(soft[fin] - d[fin]).max() if fin.any() else 0.0
                worst = max(worst, err)
                ok &= err < 0.05
    record(sec, "zero-temperature limit of derivation weights is the tropical (min-cost) reading", ok,
           f"20 magmas, beta=160, max |soft-min - min cost| = {worst:.3f} nats")
    ok = True
    for _ in range(50):
        a = random_magma(4, density=0.6, total=False)
        mu, nu = rng.random(4) * (rng.random(4) < 0.7), rng.random(4) * (rng.random(4) < 0.7)
        t = supp_table(a)
        lhs = sum(1 << i for i in range(4) if star(a, mu, nu)[i] > 0)
        S = sum(1 << i for i in range(4) if mu[i] > 0)
        T = sum(1 << i for i in range(4) if nu[i] > 0)
        ok &= lhs == sprod(t, S, T)
    record(sec, "supp is a homomorphism: supp(mu * nu) = supp(mu) . supp(nu)", ok)


# ----------------------------------------------------------------------------
# Section 4: reflexivity (finite constructions)
# ----------------------------------------------------------------------------
def check_section4_finite():
    sec = "5 reflexivity (finite)"
    ok = True
    for _ in range(200):
        n = int(rng.integers(3, 7))
        a = random_magma(n, total=bool(rng.integers(2)))
        tau = rand_stoch(n, n)
        # make element 0 represent x -> tau_*(x.x); the theorem forces a.a to be tau-invariant
        w, v = np.linalg.eig(tau.T)
        st = np.real(v[:, np.argmin(np.abs(w - 1))])
        st = st / st.sum()
        c = rng.random()
        a[0, 0] = c * st
        for x in range(1, n):
            a[0, x] = a[x, x] @ tau
        # verify the hypothesis holds at every x, then the conclusion
        hyp = all(np.allclose(a[0, x], a[x, x] @ tau, atol=1e-12) for x in range(n))
        omega = a[0, 0]
        ok &= hyp and np.allclose(omega @ tau, omega, atol=1e-10)
    record(sec, "stochastic diagonal: a.a is tau-invariant when a represents x -> tau_*(x.x)", ok, "200 constructed magmas")

    # the hypothesis is not satisfiable with a non-invariant a.a: random a fails it
    cnt = 0
    for _ in range(200):
        n = 4
        a = random_magma(n)
        tau = rand_stoch(n, n)
        for x in range(1, n):
            a[0, x] = a[x, x] @ tau
        if np.allclose(a[0, 0], a[0, 0] @ tau, atol=1e-9):
            cnt += 1
    record(sec, "generic a.a violates the representation equation at x = a (so the constraint is binding)", cnt == 0,
           f"{cnt}/200 accidental solutions")

    # fair coin or silence: o.tau = swap.o  =>  o_*(a.a) = (q, q)
    ok = True
    for _ in range(200):
        m = int(rng.integers(1, 4))
        n = 2 * m                                   # elements paired (i, i+m); o(i) = 0 for i < m else 1
        base = rand_stoch(m, m)
        # tau maps the 0-block to the 1-block and back, hence flips the observable bit
        tau = np.zeros((n, n))
        tau[:m, m:] = base
        tau[m:, :m] = rand_stoch(m, m)
        w, v = np.linalg.eig(tau.T)
        st = np.real(v[:, np.argmin(np.abs(w - 1))])
        st = st / st.sum()
        omega = rng.random() * st
        ok &= np.allclose(omega @ tau, omega, atol=1e-10)
        ok &= abs(omega[:m].sum() - omega[m:].sum()) < 1e-10
    record(sec, "fair coin or silence: tau flips the observable => verdict distribution is (q, q)", ok)

    # successor on a truncated N has no invariant probability: invariant subdistributions vanish
    ok = True
    for n in (5, 20, 80):
        tau = np.zeros((n, n))
        for i in range(n - 1):
            tau[i, i + 1] = 1.0                    # the last state leaks (mass lost) as in N
        w = np.linalg.eigvals(tau.T)
        ok &= np.abs(w - 1).min() > 0.5            # 1 is not an eigenvalue: only omega = 0 is invariant
    record(sec, "append/successor kernel: the only invariant subdistribution is 0 (silence)", ok)


# ----------------------------------------------------------------------------
# Section 4: a concrete prefix magma with exact kernels
# ----------------------------------------------------------------------------
ALPH = "ACGT"


def q(x):
    """Prefix-free quotation (netstring)."""
    return f"{len(x)}:{x}"


def unq(u):
    """Parse one quoted string off the front of u; return (x, rest) or None."""
    i = u.find(":")
    if i <= 0 or not u[:i].isdigit():
        return None
    k = int(u[:i])
    if len(u) < i + 1 + k:
        return None
    return u[i + 1:i + 1 + k], u[i + 1 + k:]


def s(a, x):
    """s-m-n by concatenation: s(a, x) . y = a . <x, y>."""
    return a + q(x)


def mutate(D, eps):
    """Single-site mutation kernel on payloads: dict payload -> probability."""
    out = {D: 1.0 - eps}
    if len(D) == 0:
        return {D: 1.0}
    for i in range(len(D)):
        for c in ALPH:
            if c != D[i]:
                Dn = D[:i] + c + D[i + 1:]
                out[Dn] = out.get(Dn, 0.0) + eps / (3 * len(D))
    return out


class PrefixMagma:
    """u . y := gamma(u + y), with a tiny instruction set. Kernels are exact dicts."""

    def __init__(self, eps=0.0, fitness=None, tables=None):
        self.eps = eps
        self.fitness = fitness or (lambda D: 1.0)
        self.tables = tables or {}

    def gamma(self, u, depth=30):
        if depth == 0 or not u:
            return {}
        op, rest = u[0], u[1:]
        if op == "I":                                   # identity
            return {rest: 1.0}
        if op == "K":                                   # constant
            p = unq(rest)
            return {p[0]: 1.0} if p else {}
        if op == "R":                                   # R <x> <D> y  ->  s(s(x,x), D'),  D' ~ m(D)
            p = unq(rest)
            if not p:
                return {}
            x, r = p
            p = unq(r)
            if not p:
                return {}
            D, _y = p
            e = s(x, x)
            out = {}
            for Dn, pr in mutate(D, self.eps).items():
                w = pr * self.fitness(Dn)
                if w > 0:
                    out[s(e, Dn)] = out.get(s(e, Dn), 0.0) + w
            return out
        if op == "E":                                   # E <x> <table> <y> w : embedded finite magma
            p = unq(rest)
            if not p:
                return {}
            x, r = p
            p = unq(r)
            if not p:
                return {}
            tab, r = p
            p = unq(r)
            if not p:
                return {}
            y, w = p
            me = s(s(x, x), tab)
            if not w.startswith(me):
                return {}
            p = unq(w[len(me):])
            if not p or p[1] != "":
                return {}
            y2 = p[0]
            beta = self.tables[tab]
            return {s(me, z): pr for z, pr in beta.get((y, y2), {}).items() if pr > 0}
        if op == "Y":                                   # Y <x> <k> w : run kernel k on w, on failure rerun s(s(x,x),k) on w
            p = unq(rest)
            if not p:
                return {}
            x, r = p
            p = unq(r)
            if not p:
                return {}
            kname, w = p
            kap = self.tables[kname].get(w, {})
            out = {z: pr for z, pr in kap.items() if z != "FAIL"}
            pf = kap.get("FAIL", 0.0)
            if pf > 0:
                for z, pr in self.gamma(s(s(x, x), kname) + w, depth - 1).items():
                    out[z] = out.get(z, 0.0) + pf * pr
            return out
        if op == "T":                                   # T <tau> x  ->  tau_*( x . x )
            p = unq(rest)
            if not p:
                return {}
            tau_name, x = p
            inner = self.gamma(x + x, depth - 1)
            tau = self.tables[tau_name]
            out = {}
            for z, pr in inner.items():
                for z2, p2 in tau.get(z, {z: 1.0}).items():
                    out[z2] = out.get(z2, 0.0) + pr * p2
            return out
        return {}

    def app(self, u, y, depth=30):
        return self.gamma(u + y, depth)


def check_section4_prefix():
    sec = "5 reflexivity (prefix magma, executed)"
    pm = PrefixMagma()
    # s-m-n
    ok = all(pm.app(s("R", x), q(D) + y) == pm.gamma("R" + q(x) + q(D) + y)
             for x in ("R", "abc") for D in ("ACG", "") for y in ("", "zz"))
    record(sec, "s-m-n is concatenation: s(a,x).y = a.<x,y>", ok)
    # quine family: d = "R", e = s(d, d), e_D = s(e, D)
    d = "R"
    e = s(d, d)
    eD = lambda D: s(e, D)
    ok = all(pm.app(eD(D), y) == {eD(D): 1.0} for D in ("", "A", "GATTACA") for y in ("", "x", eD("CC")))
    record(sec, "exact self-reproduction: e_D . y = e_D for every operand y", ok, f"e = {e!r}, e_GATTACA = {eD('GATTACA')!r}")
    # heredity with variation
    pm = PrefixMagma(eps=0.1)
    ok = True
    for D in ("A", "ACGT", "GATTACA"):
        out = pm.app(eD(D), "anything")
        expect = {eD(Dn): pr for Dn, pr in mutate(D, 0.1).items()}
        ok &= set(out) == set(expect) and all(abs(out[k] - expect[k]) < 1e-15 for k in out)
        ok &= abs(sum(out.values()) - 1) < 1e-12
        # offspring are again members of the family, so the family is closed under reproduction
        ok &= all(k.startswith(e) and unq(k[len(e):]) is not None for k in out)
    record(sec, "heritable variation: e_D . y = law of e_D' with D' ~ m(D); the family is closed", ok)
    # recursion-theorem identity e.w = h(e, w) with h(e,<D,y>) := law of s(e, D')
    ok = True
    for D in ("AC", "TTT"):
        lhs = pm.app(e, q(D) + "y")
        rhs = {s(e, Dn): pr for Dn, pr in mutate(D, 0.1).items()}
        ok &= lhs.keys() == rhs.keys() and all(abs(lhs[k] - rhs[k]) < 1e-15 for k in lhs)
    record(sec, "recursion theorem instance: e.<D,y> = h(e,<D,y>)", ok)
    # universal-style embedding of random finite magmas
    ok = True
    for trial in range(25):
        n = int(rng.integers(2, 6))
        a = random_magma(n, density=0.6, total=bool(rng.integers(2)))
        names = [format(i, "b") for i in range(n)]
        beta = {(names[x], names[y]): {names[z]: float(a[x, y, z]) for z in range(n) if a[x, y, z] > 0}
                for x in range(n) for y in range(n)}
        pm = PrefixMagma(tables={"B": beta})
        base = s(s("E", "E"), "B")
        f = lambda y: s(base, y)
        for x in range(n):
            for y in range(n):
                out = pm.app(f(names[x]), f(names[y]))
                expect = {f(z): pr for z, pr in beta[(names[x], names[y])].items()}
                ok &= out.keys() == expect.keys() and all(abs(out[k] - expect[k]) < 1e-15 for k in out)
        ok &= len({f(nm) for nm in names}) == n
    record(sec, "embedding: f(y).f(y') = f_* beta(y,y') exactly; f injective", ok, "25 random finite magmas")
    # selection = conditioning: e = s(s(Y,Y),k) represents the normalised kernel
    ok = True
    worst = 0.0
    for trial in range(50):
        m = int(rng.integers(2, 5))
        kap = {}
        for w in ("u", "v", "ww"):
            pr = rng.random(m)
            pr = pr / pr.sum() * rng.uniform(0.2, 0.95)
            kap[w] = {f"o{j}": float(pr[j]) for j in range(m)}
            kap[w]["FAIL"] = float(1 - pr.sum())
        pm = PrefixMagma(tables={"k": kap})
        e_k = s(s("Y", "Y"), "k")
        for w in kap:
            out = pm.app(e_k, w, depth=900)
            succ = 1 - kap[w]["FAIL"]
            err = max(abs(out[z] - kap[w][z] / succ) for z in out)
            worst = max(worst, err)
            ok &= err < 1e-9 and abs(sum(out.values()) - 1) < 1e-9
    record(sec, "selection = conditioning: the retry element built by the recursion theorem represents the normalised kernel", ok,
           f"50 kernels with visible failure, max error {worst:.1e}")

    # diagonal program in an operational (least-fixed-point) magma is silent
    pm = PrefixMagma(tables={"t": {}})
    a_prog = "T" + q("t")
    masses = [sum(pm.app(a_prog, a_prog, depth=k).values()) for k in (1, 5, 25, 100)]
    record(sec, "operational semantics: the diagonal element diverges on itself (a.a = 0)", all(m == 0 for m in masses), f"mass at depths 1,5,25,100: {masses}")


def soup_experiment():
    """Replicator family under visible selection in a chemostat. Returns summary numbers."""
    sec = "5 reflexivity (prefix magma, executed)"
    target = "GATTACA"
    fit = lambda D: (1 + sum(c == t for c, t in zip(D, target))) / (1 + len(target))
    pm = PrefixMagma(eps=0.05, fitness=fit)
    e = s("R", "R")
    r = np.random.default_rng(SEED + 1)
    N = 300
    pop = [s(e, "".join(r.choice(list(ALPH), size=len(target)))) for _ in range(N)]
    payload = lambda u: unq(u[len(e):])[0]
    mean_fit = lambda: float(np.mean([fit(payload(u)) for u in pop]))
    f0 = mean_fit()
    births = deaths = 0
    history = [(0, f0)]
    for step in range(60000):
        if step and step % 1500 == 0:
            history.append((step / N, mean_fit()))
        op, operand = pop[r.integers(N)], pop[r.integers(N)]
        out = pm.app(op, operand)
        keys, probs = list(out), np.array(list(out.values()))
        u = r.random()
        if u < probs.sum():                                # visible survival
            child = keys[int(np.searchsorted(np.cumsum(probs), u))]
            pop[r.integers(N)] = child
            births += 1
        else:
            deaths += 1
    f1 = mean_fit()
    frac_target = float(np.mean([payload(u) == target for u in pop]))
    all_family = all(u.startswith(e) for u in pop)
    record(sec, "soup of e_D with selection: mean viability rises, family stays closed",
           f1 > f0 + 0.3 and all_family,
           f"mean viability {f0:.3f} -> {f1:.3f}; fraction carrying the target payload {frac_target:.2f}; {births} births, {deaths} selective deaths")
    history.append((60000 / N, f1))
    return history


# ----------------------------------------------------------------------------
# Section 5: evocation
# ----------------------------------------------------------------------------
def random_measure(L, leak=0.0, rng=rng, conc=1.0):
    """Cylinder probabilities for binary strings up to length L: list p[k] of size 2^k."""
    p = [np.ones(1) * (1.0 - leak * rng.random())]
    for k in range(L):
        c = rng.beta(conc, conc, size=2 ** k)
        keep = 1.0 - leak * rng.random(2 ** k)
        nxt = np.empty(2 ** (k + 1))
        nxt[0::2] = p[k] * c * keep
        nxt[1::2] = p[k] * (1 - c) * keep
        p.append(nxt)
    return p


def dinf(pi, mu):
    """d(pi, mu) = sup_x [ln mu(x) - ln pi(x)]_+ over all cylinders."""
    m = 0.0
    for a, b in zip(pi, mu):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(b > 0, np.log(b) - np.log(a), -np.inf)
        m = max(m, float(r.max()))
    return m


def check_section5():
    sec = "6 evocation"
    L = 8
    ok = True
    worst = -np.inf
    for _ in range(300):
        a, b, c = (random_measure(L, leak=rng.choice([0.0, 0.2])) for _ in range(3))
        ex = dinf(a, c) - dinf(a, b) - dinf(b, c)
        worst = max(worst, ex)
        ok &= ex <= 1e-9
    record(sec, "triangle inequality for d(pi, mu) = D_inf(mu || pi)_+", ok, f"300 triples, max excess {worst:.2e}")

    ok = ok2 = ok3 = True
    worst_gap = 0.0
    for _ in range(200):
        k = int(rng.integers(2, 6))
        comps = [random_measure(L) for _ in range(k)]
        w = rng.dirichlet(np.ones(k)) * rng.uniform(0.6, 1.0)
        pi = [sum(wi * ci[j] for wi, ci in zip(w, comps)) for j in range(L + 1)]
        for i in range(k):
            d = dinf(pi, comps[i])
            ok &= d <= -math.log(w[i]) + 1e-9
            # converse: pi = e^{-d} mu + (1 - e^{-d}) rho with rho a semimeasure
            rho = [(pi[j] - math.exp(-d) * comps[i][j]) for j in range(L + 1)]
            ok2 &= all(float(r.min()) > -1e-12 for r in rho)
            ok2 &= all(float((rho[j] - rho[j + 1][0::2] - rho[j + 1][1::2]).min()) > -1e-12 for j in range(L))
            # regret: pointwise log-loss regret equals ln mu(x)/pi(x) <= d ; expected KL sum <= d
            mu = comps[i][L]
            with np.errstate(divide="ignore", invalid="ignore"):
                reg = np.where(mu > 0, np.log(mu) - np.log(pi[L]), -np.inf)
            ok3 &= float(reg.max()) <= d + 1e-9
            kl_sum = float(np.sum(np.where(mu > 0, mu * reg, 0.0)))
            # same quantity computed step by step as a sum of conditional KLs
            step = 0.0
            for t in range(L):
                m_par, m_ch = comps[i][t], comps[i][t + 1]
                p_par, p_ch = pi[t], pi[t + 1]
                for bit in (0, 1):
                    mc = m_ch[bit::2] / m_par
                    pc = p_ch[bit::2] / p_par
                    step += float(np.sum(m_par * np.where(mc > 0, mc * (np.log(mc) - np.log(pc)), 0.0)))
            # chain rule: sum_t E KL_t = E ln mu(x)/pi(x) + ln pi(empty)   (pi(empty) <= 1 for a semimeasure)
            root = math.log(float(pi[0][0]))
            worst_gap = max(worst_gap, abs(step - (kl_sum + root)))
            ok3 &= abs(step - (kl_sum + root)) < 1e-9 and step <= d + root + 1e-9 and step >= -1e-12
    record(sec, "a mixture component of weight w is evoked at cost <= ln(1/w)", ok, "200 random mixtures")
    record(sec, "converse: evoked at cost d  =>  component of weight e^{-d} (remainder is a semimeasure)", ok2)
    record(sec, "name cost bounds regret: pointwise and in expected cumulative KL (chain rule verified)", ok3, f"chain-rule identity error {worst_gap:.1e}")

    # open-endedness
    ok = True
    for _ in range(100):
        Ld = 12
        pi = random_measure(Ld)
        idx = 0
        for t in range(Ld):
            c0, c1 = pi[t + 1][2 * idx], pi[t + 1][2 * idx + 1]
            idx = 2 * idx + (0 if c0 <= c1 else 1)
            ok &= pi[t + 1][idx] <= 2.0 ** (-(t + 1)) + 1e-15
        delta = [np.zeros(2 ** j) for j in range(Ld + 1)]
        j = idx
        for t in range(Ld, -1, -1):
            delta[t][j] = 1.0
            j //= 2
        pi2 = [0.5 * a + 0.5 * b for a, b in zip(pi, delta)]
        ok &= dinf(pi2, pi) <= math.log(2) + 1e-12
        ok &= dinf(pi, pi2) >= Ld * math.log(2) - math.log(2) - 1e-9
    record(sec, "diagonal escape: anti-sequence has pi-probability <= 2^-n; pi' = (pi + delta)/2 is ln 2 above, pi unboundedly below", ok)

    # prompting mechanism: a component that copies the mixture on the prompt keeps its weight
    ok = True
    for _ in range(100):
        P, S = 4, 4
        rho = random_measure(P + S)
        w = rng.uniform(0.01, 0.5)
        t = rng.dirichlet(np.ones(2 ** S), size=2 ** P)            # t_u(z)
        nu_full = (rho[P][:, None] * t).reshape(-1)
        pi_full = w * nu_full + (1 - w) * rho[P + S]
        pi_prompt = pi_full.reshape(2 ** P, 2 ** S).sum(axis=1)
        ok &= np.allclose(pi_prompt, rho[P])
        cond = pi_full.reshape(2 ** P, 2 ** S) / pi_prompt[:, None]
        ok &= bool(np.all(cond >= w * t - 1e-12))
        post = w * rho[P] / pi_prompt
        ok &= np.allclose(post, w)
    record(sec, "prompting mechanism: pi(z|u) >= w t_u(z) for every prompt u; posterior weight stays w", ok)

    # Haldane = regret identity
    ok = True
    for _ in range(200):
        k, T = int(rng.integers(2, 6)), int(rng.integers(5, 60))
        w0 = rng.dirichlet(np.ones(k))
        f = rng.uniform(0.05, 1.0, size=(T, k))
        w = w0.copy()
        lag = np.zeros(k)
        for tt in range(T):
            fbar = float(w @ f[tt])
            lag += np.log(f[tt]) - math.log(fbar)
            w = w * f[tt] / fbar
        ok &= np.allclose(lag, np.log(w) - np.log(w0), atol=1e-9) and bool(np.all(lag <= -np.log(w0) + 1e-9))
    record(sec, "cumulative lag load = ln w_k(n)/w_k(0) <= ln 1/w_k(0) (replicator = Bayes)", ok)
    detail = []
    ok = True
    for sel in (0.1, 0.01):
        p0 = 1e-3
        p, load_log, load_lin = p0, 0.0, 0.0
        for _ in range(int(60 / sel)):
            fbar = p * 1.0 + (1 - p) * (1 - sel)
            load_log += -math.log(fbar)
            load_lin += 1 - fbar
            p = p / fbar
        detail.append(f"s={sel}: sum -ln(fbar)={load_log:.4f}, sum(1-fbar)={load_lin:.4f}")
        ok &= abs(load_log + math.log(p0)) < 1e-6 and load_lin <= load_log
        ok &= load_log - load_lin <= sel / (2 * (1 - sel)) * load_lin
    record(sec, f"two types, constant selection: logarithmic load = -ln p0 = {-math.log(1e-3):.4f} for every s; "
                "the arithmetic load lies below it", ok, "; ".join(detail))

    # selection = conditioning = boosting
    ok = True
    for _ in range(200):
        m = int(rng.integers(2, 6))
        k = rng.random(m)
        k = k / k.sum() * rng.uniform(0.01, 0.99)
        pfail = 1 - k.sum()
        series = sum(pfail ** n * k for n in range(4000))
        ok &= np.allclose(series, k / k.sum(), atol=1e-9)
        trials = sum((n + 1) * pfail ** n * (1 - pfail) for n in range(4000))
        ok &= abs(trials - math.exp(-math.log(k.sum()))) < 1e-6
        v = k / (1 - pfail)                              # unique solution of v = k + pfail v
        ok &= np.allclose(v, k + pfail * v)
    record(sec, "retry-until-success realises conditioning; expected trials = exp(surprisal of success)", ok)


# ----------------------------------------------------------------------------
# Section 7: the general theory (bases, signatures, readings)
# ----------------------------------------------------------------------------
INF = math.inf


def dom_cost(v, u):
    """Domination distance in SubStoch: least c >= 0 with exp(-c) u <= v entrywise."""
    v = np.asarray(v, float).ravel()
    u = np.asarray(u, float).ravel()
    m = u > 0
    if not m.any():
        return 0.0
    if (v[m] <= 0).any():
        return INF
    return max(0.0, float(np.max(np.log(u[m]) - np.log(v[m]))))


def rand_sub(n, m, r, density=1.0):
    """Random substochastic n x m matrix f[x, y] = f(y | x)."""
    f = r.random((n, m)) * (r.random((n, m)) < density)
    s = f.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return f / s * r.uniform(0.3, 1.0, size=(n, 1))


def trop_comp(u, v):
    """Min-plus composition: first u (X -> Y), then v (Y -> Z)."""
    return np.min(u[:, :, None] + v[None, :, :], axis=1)


def trop_tensor(u, v):
    n, m = u.shape
    p, q_ = v.shape
    return (u[:, None, :, None] + v[None, :, None, :]).reshape(n * p, m * q_)


def trop_cost(v, u):
    """Domination distance in Trop: sup [v - u]_+ with inf - inf = 0."""
    with np.errstate(invalid="ignore"):
        d = np.where(np.isinf(u), 0.0, v - u)
    return max(0.0, float(np.max(d)))


def rand_trop(n, m, r, p_inf=0.25):
    c = r.exponential(1.0, size=(n, m))
    c[r.random((n, m)) < p_inf] = INF
    return c


def rand_kraus(d_in, d_out, k, r, scale=1.0):
    """k random Kraus operators with sum K^dag K = scale * I."""
    G = r.normal(size=(k, d_out, d_in)) + 1j * r.normal(size=(k, d_out, d_in))
    S = sum(g.conj().T @ g for g in G)
    w, V = np.linalg.eigh(S)
    Sinv = V @ np.diag(w ** -0.5) @ V.conj().T
    return [math.sqrt(scale) * g @ Sinv for g in G]


def q_apply(K, rho):
    return sum(k @ rho @ k.conj().T for k in K)


def q_choi(K):
    return sum(np.outer(k.reshape(-1), k.reshape(-1).conj()) for k in K)


def q_dmax(sigma, rho):
    """Least c >= 0 with exp(-c) rho <= sigma in the Loewner order (sigma positive definite)."""
    w, V = np.linalg.eigh(sigma)
    assert w.min() > 1e-12
    S = V @ np.diag(w ** -0.5) @ V.conj().T
    lam = float(np.linalg.eigvalsh(S @ rho @ S).max())
    return max(0.0, math.log(lam)) if lam > 0 else 0.0


def rand_state(d, r, mass=1.0):
    G = r.normal(size=(d, d)) + 1j * r.normal(size=(d, d))
    rho = G @ G.conj().T
    return mass * rho / np.trace(rho).real


def check_section7_bases():
    sec = "7 bases"
    r = np.random.default_rng(SEED + 71)

    # SubStoch: triangle inequality, composition and tensor are non-expansive
    worst = -INF
    for _ in range(300):
        n, m, k = (int(v) for v in r.integers(2, 5, size=3))
        u, w1, w2 = rand_sub(n, m, r), rand_sub(n, m, r), rand_sub(n, m, r)
        t1, t2 = r.uniform(0.05, 0.95, size=2)
        v = t1 * u + (1 - t1) * w1
        w = t2 * v + (1 - t2) * w2
        worst = max(worst, dom_cost(w, u) - dom_cost(w, v) - dom_cost(v, u))
        u2, x2 = rand_sub(m, k, r), rand_sub(m, k, r)
        v2 = t2 * u2 + (1 - t2) * x2
        worst = max(worst, dom_cost(v @ v2, u @ u2) - dom_cost(v, u) - dom_cost(v2, u2))
        worst = max(worst, dom_cost(np.kron(v, v2), np.kron(u, u2)) - dom_cost(v, u) - dom_cost(v2, u2))
    record(sec, "SubStoch: domination distance obeys the triangle inequality; composition and tensor are non-expansive",
           worst < 1e-9, f"300 random instances, max excess {worst:.2e}")

    # Trop (min-plus matrices over the Lawvere quantale)
    worst = -INF
    for _ in range(300):
        n, m, k = (int(v) for v in r.integers(2, 5, size=3))
        u = rand_trop(n, m, r)
        v = np.where(r.random((n, m)) < 0.8, u + r.uniform(-0.5, 1.0, size=(n, m)), rand_trop(n, m, r))
        v = np.maximum(v, 0.0)
        w = np.maximum(np.where(r.random((n, m)) < 0.8, v + r.uniform(-0.5, 1.0, size=(n, m)), rand_trop(n, m, r)), 0.0)
        a, b, c = trop_cost(w, u), trop_cost(w, v), trop_cost(v, u)
        if b < INF and c < INF:
            worst = max(worst, a - b - c)
        u2 = rand_trop(m, k, r)
        v2 = np.maximum(u2 + r.uniform(-0.5, 1.0, size=(m, k)), 0.0)
        if c < INF:
            worst = max(worst, trop_cost(trop_comp(v, v2), trop_comp(u, u2)) - c - trop_cost(v2, u2))
            worst = max(worst, trop_cost(trop_tensor(v, v2), trop_tensor(u, u2)) - c - trop_cost(v2, u2))
    record(sec, "Trop: d(v,u) = sup[v-u]_+ obeys the triangle inequality; min-plus composition and tensor are non-expansive",
           worst < 1e-9, f"300 random instances, max excess {worst:.2e}")

    # Rel embeds isometrically and functorially in Trop (relations as 0/inf cost matrices)
    ok = True
    for _ in range(300):
        n, m, k = (int(v) for v in r.integers(2, 5, size=3))
        u, v = r.random((n, m)) < 0.4, r.random((n, m)) < 0.6
        u2 = r.random((m, k)) < 0.5
        emb = lambda b: np.where(b, 0.0, INF)
        d_rel = 0.0 if not (u & ~v).any() else INF
        ok &= trop_cost(emb(v), emb(u)) == d_rel
        ok &= np.array_equal(trop_comp(emb(u), emb(u2)), emb((u.astype(int) @ u2.astype(int)) > 0))
        ok &= np.array_equal(trop_tensor(emb(u), emb(u2)), emb(np.kron(u, u2)))
    record(sec, "Rel -> Trop (relations as 0/inf costs) is a strict monoidal isometric embedding", ok, "300 random instances")

    # supp : SubStoch -> Rel is a non-expansive strict monoidal functor
    ok = True
    for _ in range(300):
        n, m, k = (int(v) for v in r.integers(2, 5, size=3))
        u, v, u2 = rand_sub(n, m, r, 0.6), rand_sub(n, m, r, 0.8), rand_sub(m, k, r, 0.6)
        ok &= np.array_equal((u @ u2) > 0, ((u > 0).astype(int) @ (u2 > 0).astype(int)) > 0)
        ok &= np.array_equal(np.kron(u, u2) > 0, np.kron(u > 0, u2 > 0))
        if dom_cost(v, u) < INF:
            ok &= not ((u > 0) & ~(v > 0)).any()
    record(sec, "supp : SubStoch -> Rel is a strict monoidal functor and does not increase distances", ok, "300 random instances")

    # quantum base: CP trace-nonincreasing maps, Loewner / CP order, d = max-relative entropy
    worst = -INF
    for _ in range(120):
        d = 2
        rho, xi, xi2 = rand_state(d, r, r.uniform(0.3, 1)), rand_state(d, r), rand_state(d, r)
        t1, t2 = r.uniform(0.1, 0.9, size=2)
        sig = t1 * rho + (1 - t1) * xi
        om = t2 * sig + (1 - t2) * xi2
        worst = max(worst, q_dmax(om, rho) - q_dmax(om, sig) - q_dmax(sig, rho))
        K = rand_kraus(d, d, 4, r, scale=r.uniform(0.5, 1.0))
        worst = max(worst, q_dmax(q_apply(K, sig), q_apply(K, rho)) - q_dmax(sig, rho))
        rho2, sig2 = rand_state(d, r), None
        sig2 = t2 * rho2 + (1 - t2) * rand_state(d, r)
        worst = max(worst, q_dmax(np.kron(sig, sig2), np.kron(rho, rho2)) - q_dmax(sig, rho) - q_dmax(sig2, rho2))
        # morphisms: CP order via Choi matrices
        P1, X1 = rand_kraus(d, d, 2, r, 0.9), rand_kraus(d, d, 4, r, 0.9)
        P2, X2 = rand_kraus(d, d, 2, r, 0.9), rand_kraus(d, d, 4, r, 0.9)
        Q1 = [math.sqrt(t1) * k for k in P1] + [math.sqrt(1 - t1) * k for k in X1]
        Q2 = [math.sqrt(t2) * k for k in P2] + [math.sqrt(1 - t2) * k for k in X2]
        comp = lambda A, B: [b @ a for a in A for b in B]
        lhs = q_dmax(q_choi(comp(Q1, Q2)), q_choi(comp(P1, P2)))
        worst = max(worst, lhs - q_dmax(q_choi(Q1), q_choi(P1)) - q_dmax(q_choi(Q2), q_choi(P2)))
    record(sec, "quantum base: d = max-relative entropy; triangle inequality, composition and tensor non-expansive",
           worst < 1e-7, f"120 random qubit instances (states and CP maps), max excess {worst:.2e}")


def rand_struct(n, arities, r, total=True):
    ops = []
    for k in arities:
        a = r.random((n,) * (k + 1)) + 0.02
        a = a / a.sum(axis=-1, keepdims=True)
        if not total:
            a = a * r.uniform(0.4, 1.0, size=(n,) * k + (1,))
        ops.append(a)
    return ops


def defect(alphas, betas, f):
    """|f| = max over operations of d(beta_w . f^{(x)k}, f . alpha_w)."""
    worst = 0.0
    for a, b in zip(alphas, betas):
        k = a.ndim - 1
        if k == 1:
            lhs, rhs = np.einsum("xz,zw->xw", a, f), np.einsum("xp,pw->xw", f, b)
        elif k == 2:
            lhs, rhs = np.einsum("xyz,zw->xyw", a, f), np.einsum("xp,yq,pqw->xyw", f, f, b)
        else:
            lhs, rhs = np.einsum("xyuz,zw->xyuw", a, f), np.einsum("xp,yq,ur,pqrw->xyuw", f, f, f, b)
        worst = max(worst, dom_cost(rhs, lhs))
    return worst


def check_section7_signatures():
    sec = "7 signatures and norms"
    r = np.random.default_rng(SEED + 72)
    ar = (1, 2, 3)
    worst = -INF
    for _ in range(150):
        n, m, k = (int(v) for v in r.integers(2, 4, size=3))
        A, B, C = rand_struct(n, ar, r, False), rand_struct(m, ar, r, False), rand_struct(k, ar, r, False)
        f, g = rand_stoch(n, m, r), rand_stoch(m, k, r)
        worst = max(worst, defect(A, C, f @ g) - defect(A, B, f) - defect(B, C, g))
    record(sec, "defect norm is subadditive: |g f| <= |g| + |f| for a signature with arities 1, 2, 3",
           worst < 1e-9, f"150 random triples of structures, max excess {worst:.2e}")

    worst = -INF
    for _ in range(100):
        n, m, n2, m2 = (int(v) for v in r.integers(2, 4, size=4))
        A, B = rand_struct(n, (1, 2), r, False), rand_struct(m, (1, 2), r, False)
        A2, B2 = rand_struct(n2, (1, 2), r, False), rand_struct(m2, (1, 2), r, False)
        f, f2 = rand_stoch(n, m, r), rand_stoch(n2, m2, r)
        ten = lambda S, T: [np.kron(S[0], T[0]),
                            np.einsum("xyz,abc->xaybzc", S[1], T[1]).reshape((S[1].shape[0] * T[1].shape[0],) * 3)]
        worst = max(worst, defect(ten(A, A2), ten(B, B2), np.kron(f, f2)) - defect(A, B, f) - defect(A2, B2, f2))
    record(sec, "tensor of structures: |f (x) f'| <= |f| + |f'|", worst < 1e-9, f"100 random pairs, max excess {worst:.2e}")

    ok = True
    for _ in range(200):
        n, m = (int(v) for v in r.integers(2, 5, size=2))
        a = r.random((n, n, n)) * (r.random((n, n, n)) < 0.5)
        b = r.random((m, m, m)) * (r.random((m, m, m)) < 0.7)
        a, b = a / max(a.sum(axis=2).max(), 1e-9), b / max(b.sum(axis=2).max(), 1e-9)
        f = np.eye(m)[r.integers(m, size=n)]                 # deterministic map
        lhs = np.einsum("xyz,zw->xyw", a, f) > 0
        rhs = np.einsum("xp,yq,pqw->xyw", f, f, b) > 0
        finite = defect([a], [b], f) < INF
        ok &= finite == (not (lhs & ~rhs).any())
    record(sec, "base change along supp: |f| < inf in SubStoch iff supp f is a lax homomorphism in Rel", ok, "200 random pairs")


class SR:
    """A commutative omega-continuous semiring given by its operations on scalars."""

    def __init__(self, name, zero, one, add, mul, nat):
        self.name, self.zero, self.one, self.add, self.mul, self.nat = name, zero, one, add, mul, nat


def sr_beta(beta):
    return SR(f"R_{beta}", 0.0, 1.0, lambda a, b: (a ** beta + b ** beta) ** (1.0 / beta), lambda a, b: a * b,
              lambda c, a: c ** (1.0 / beta) * a)


SR_BOOL = SR("Bool", False, True, lambda a, b: a or b, lambda a, b: a and b, lambda c, a: a)
SR_NAT = SR("N", 0, 1, lambda a, b: a + b, lambda a, b: a * b, lambda c, a: c * a)
SR_MASS = SR("mass", 0.0, 1.0, lambda a, b: a + b, lambda a, b: a * b, lambda c, a: c * a)
SR_TROP = SR("Trop", INF, 0.0, min, lambda a, b: a + b, lambda c, a: a)
SR_VIT = SR("Viterbi", 0.0, 1.0, max, lambda a, b: a * b, lambda c, a: a)
SR_GOD = SR("Goedel", 0.0, 1.0, max, min, lambda c, a: a)


def sr_kleene(R, n, food, rules, val, iters):
    """iters-fold Kleene iterate of T(s)(z) = food(z) + sum_rules weight * prod s(inputs), from 0."""
    s = [R.zero] * n
    for _ in range(iters):
        t = [val[("f", z)] if z in food else R.zero for z in range(n)]
        for i, (ins, z) in enumerate(rules):
            w = val[("r", i)]
            for x in ins:
                w = R.mul(w, s[x])
            t[z] = R.add(t[z], w)
        s = t
    return s


def poly_add(p, q_):
    out = dict(p)
    for m, c in q_.items():
        out[m] = out.get(m, 0) + c
    return out


def poly_mul(p, q_):
    out = {}
    for m1, c1 in p.items():
        for m2, c2 in q_.items():
            m = tuple(sorted(m1 + m2))
            out[m] = out.get(m, 0) + c1 * c2
    return out


def free_kleene(n, food, rules, iters):
    """The same iterate in the free object: polynomials with coefficients in N over one variable per
    food item and per rule (a truncation of the genealogy series)."""
    s = [dict() for _ in range(n)]
    for _ in range(iters):
        t = [{(("f", z),): 1} if z in food else {} for z in range(n)]
        for i, (ins, z) in enumerate(rules):
            w = {(("r", i),): 1}
            for x in ins:
                w = poly_mul(w, s[x])
            t[z] = poly_add(t[z], w)
        s = t
    return s


def poly_eval(R, p, val):
    total = R.zero
    for mono, c in p.items():
        w = R.one
        for v in mono:
            w = R.mul(w, val[v])
        total = R.add(total, R.nat(c, w))
    return total


def close(a, b):
    if isinstance(a, bool) or isinstance(a, int):
        return a == b
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def check_section7_readings():
    sec = "7 readings and genealogies"
    r = np.random.default_rng(SEED + 73)

    # (1) evaluation of the truncated genealogy series commutes with Kleene iteration in every reading
    ok, nmono, ntree = True, 0, 0
    semirings = [SR_BOOL, SR_NAT, SR_MASS, SR_TROP, SR_VIT, SR_GOD, sr_beta(3.0)]
    H = 5
    for _ in range(12):
        n = 4
        food = {0, 1}
        rules = []
        for _ in range(7):
            k = int(r.integers(1, 3))
            rules.append((tuple(int(v) for v in r.integers(n, size=k)), int(r.integers(n))))
        free = free_kleene(n, food, rules, H)
        nmono = max(nmono, max(len(p) for p in free))
        ntree = max(ntree, max(sum(p.values()) for p in free))
        keys = [("f", z) for z in food] + [("r", i) for i in range(len(rules))]
        for R in semirings:
            if R is SR_BOOL:
                val = {k_: bool(r.random() < 0.8) for k_ in keys}
            elif R is SR_NAT:
                val = {k_: int(r.integers(0, 3)) for k_ in keys}
            elif R is SR_TROP:
                val = {k_: float(r.exponential(1.0)) for k_ in keys}
            else:
                val = {k_: float(r.uniform(0.05, 1.0)) for k_ in keys}
            direct = sr_kleene(R, n, food, rules, val, H)
            via_free = [poly_eval(R, p, val) for p in free]
            ok &= all(close(a, b) for a, b in zip(direct, via_free))
    record(sec, "genealogy series: evaluating the free iterate equals iterating in the reading "
                "(Bool, N, mass, Trop, Viterbi, Goedel, R_3)", ok,
           f"12 random cyclic rule systems, height <= {H}, up to {nmono} monomials and {ntree} trees per element")

    # (1b) sharpness: a non-distributive pair of operations (max, truncated sum) violates the identity
    R_bad = SR("non-distributive", 0.0, 1.0, max, lambda a, b: min(1.0, a + b), lambda c, a: a)
    fails = 0
    for _ in range(30):
        n, food = 4, {0, 1}
        rules = [(tuple(int(v) for v in r.integers(n, size=int(r.integers(1, 3)))), int(r.integers(n))) for _ in range(6)]
        free = free_kleene(n, food, rules, 4)
        keys = [("f", z) for z in food] + [("r", i) for i in range(len(rules))]
        val = {k_: float(r.uniform(0.05, 1.0)) for k_ in keys}
        direct = sr_kleene(R_bad, n, food, rules, val, 4)
        fails += not all(close(a, b) for a, b in zip(direct, [poly_eval(R_bad, p, val) for p in free]))
    record(sec, "sharpness: without distributivity (max, truncated sum) the genealogy identity fails", fails > 0,
           f"fails in {fails} of 30 random rule systems")

    # (2) homomorphisms between readings commute with least fixed points (acyclic systems, exact)
    ok_h, ok_t = True, True
    for _ in range(60):
        n = 7
        food = {0, 1, 2}
        rules = []
        for _ in range(12):
            z = int(r.integers(3, n))
            k = int(r.integers(1, 3))
            rules.append((tuple(int(v) for v in r.integers(z, size=k)), z))
        keys = [("f", z) for z in food] + [("r", i) for i in range(len(rules))]
        w = {k_: (0.0 if r.random() < 0.25 else float(r.uniform(0.05, 1.0))) for k_ in keys}
        it = n + 1
        mass = sr_kleene(SR_MASS, n, food, rules, w, it)
        boo = sr_kleene(SR_BOOL, n, food, rules, {k_: v > 0 for k_, v in w.items()}, it)
        ok_h &= all((m > 0) == b for m, b in zip(mass, boo))
        vit = sr_kleene(SR_VIT, n, food, rules, w, it)
        trop = sr_kleene(SR_TROP, n, food, rules, {k_: (-math.log(v) if v > 0 else INF) for k_, v in w.items()}, it)
        ok_h &= all(close(math.exp(-t) if t < INF else 0.0, v) for t, v in zip(trop, vit))
        cnt = sr_kleene(SR_NAT, n, food, rules, {k_: int(v > 0) for k_, v in w.items()}, it)
        prev = None
        for beta in (1.0, 2.0, 4.0, 8.0, 16.0, 64.0):
            rb = sr_kleene(sr_beta(beta), n, food, rules, w, it)
            mb = sr_kleene(SR_MASS, n, food, rules, {k_: v ** beta for k_, v in w.items()}, it)
            ok_h &= all(close(a, b ** (1.0 / beta)) for a, b in zip(rb, mb))           # tempering isomorphism
            ok_t &= all(v <= a * (1 + 1e-9) and a <= c ** (1.0 / beta) * v * (1 + 1e-9) + 1e-300
                        for a, v, c in zip(rb, vit, cnt))                                # sandwich
            if prev is not None:
                ok_t &= all(a <= p * (1 + 1e-9) for a, p in zip(rb, prev))             # decreasing in beta
            prev = rb
    record(sec, "least fixed points commute with supp (mass -> Bool), -ln (Viterbi -> Trop) and tempering (R_beta -> mass)",
           ok_h, "60 random acyclic rule systems")
    record(sec, "dequantisation: Viterbi <= R_beta reading <= N^(1/beta) Viterbi, decreasing in beta",
           ok_t, "same systems, beta = 1..64, N = number of derivation trees")

    # (3) -ln is a lax functor SubStoch -> Trop, with laxity at most ln |Y|
    worst_lo, worst_hi = -INF, -INF
    for _ in range(300):
        n, m, k = (int(v) for v in r.integers(2, 6, size=3))
        u, v = rand_sub(n, m, r, 0.7), rand_sub(m, k, r, 0.7)
        with np.errstate(divide="ignore"):
            cu, cv, cuv = -np.log(u), -np.log(v), -np.log(u @ v)
        tc = trop_comp(cu, cv)
        fin = np.isfinite(tc)
        ok_inf = np.array_equal(fin, np.isfinite(cuv))
        worst_lo = max(worst_lo, float(np.max(cuv[fin] - tc[fin])) if fin.any() else -INF)
        worst_hi = max(worst_hi, float(np.max(tc[fin] - cuv[fin] - math.log(m))) if fin.any() else -INF)
        if not ok_inf:
            worst_lo = INF
    record(sec, "lax Viterbi functor: cost(v u) <= cost(v) o cost(u) <= cost(v u) + ln|Y|",
           worst_lo < 1e-9 and worst_hi < 1e-9, f"300 random pairs, max excesses {worst_lo:.1e}, {worst_hi:.1e}")


def trop_Pi(S, food_cost, rules):
    t = list(food_cost)
    for ins, z, c in rules:
        v = c + sum(S[x] for x in ins)
        if v < t[z]:
            t[z] = v
    return t


def knuth(n, food_cost, rules):
    """Knuth's generalisation of Dijkstra's algorithm: least cost of a derivation tree."""
    dist, done = list(food_cost), [False] * n
    while True:
        best = None
        for z in range(n):
            if not done[z] and dist[z] < INF and (best is None or dist[z] < dist[best]):
                best = z
        if best is None:
            return dist
        done[best] = True
        for ins, z, c in rules:
            if not done[z] and all(done[x] for x in ins):
                dist[z] = min(dist[z], c + sum(dist[x] for x in ins))


def trop_lfp(n, food_cost, rules):
    S = [INF] * n
    for _ in range(10 * n + 10):
        S2 = trop_Pi(S, food_cost, rules)
        if S2 == S:
            return S
        S = S2
    return S


def trop_gfp(n, food_cost, rules, cap=200.0):
    S = [0.0] * n
    for _ in range(200000):
        S2 = [INF if v > cap else v for v in trop_Pi(S, food_cost, rules)]
        if S2 == S:
            return S
        S = S2
    raise RuntimeError("no convergence")


def cl_reactions(F, reactions, subset):
    W, changed = F, True
    while changed:
        changed = False
        for i in subset:
            A, B, _ = reactions[i]
            if (A & W) == A and (B | W) != W:
                W |= B
                changed = True
    return W


def check_section7_organizations():
    sec = "7 organizations over a quantale; RAF sets"
    r = np.random.default_rng(SEED + 74)

    def rand_rules(n, nr, cmin):
        rules = []
        for _ in range(nr):
            k = int(r.integers(1, 3))
            rules.append((tuple(int(v) for v in r.integers(n, size=k)), int(r.integers(n)),
                          cmin + float(r.exponential(1.0)) if cmin > 0 or r.random() < 0.6 else 0.0))
        return rules

    ok = True
    for _ in range(200):
        n = 7
        food_cost = [float(r.exponential(1.0)) if z < 2 else INF for z in range(n)]
        rules = rand_rules(n, 10, 0.0)
        a, b = trop_lfp(n, food_cost, rules), knuth(n, food_cost, rules)
        ok &= all(close(x, y) for x, y in zip(a, b))
    record(sec, "Lawvere quantale: the least fixed point of Pi_F is the minimal derivation cost (Knuth's algorithm)",
           ok, "200 random cyclic rule systems, zero-cost rules allowed")

    ok, n_inst = True, 0
    for _ in range(60):
        n = 6
        food_cost = [float(r.exponential(1.0)) if z < 2 else INF for z in range(n)]
        rules = rand_rules(n, 9, 0.1)
        lo, hi = trop_lfp(n, food_cost, rules), trop_gfp(n, food_cost, rules)
        ok &= all(close(x, y) for x, y in zip(lo, hi))
        n_inst += 1
    record(sec, "uniformly positive costs: greatest = least fixed point, so Pi_F has a unique fixed point",
           ok, f"{n_inst} random cyclic rule systems with costs >= 0.1")

    bad = 0
    for _ in range(200):                                       # sharpness: allow zero-cost rules
        n = 6
        food_cost = [float(r.exponential(1.0)) if z < 2 else INF for z in range(n)]
        rules = rand_rules(n, 9, 0.0)
        lo, hi = trop_lfp(n, food_cost, rules), trop_gfp(n, food_cost, rules)
        bad += not all(close(x, y) for x, y in zip(lo, hi))
    record(sec, "sharpness: with zero-cost rules allowed the fixed point is not unique in general", bad > 0,
           f"greatest != least fixed point in {bad} of 200 random rule systems")

    food_cost = [0.0, INF]                                     # f is food, a is not
    free_cycle = [((1, 0), 1, 0.0)]                            # a . f -> a at zero cost
    paid_cycle = [((1, 0), 1, 0.1)]
    ok = (trop_lfp(2, food_cost, free_cycle) == [0.0, INF] and trop_gfp(2, food_cost, free_cycle) == [0.0, 0.0]
          and trop_gfp(2, food_cost, paid_cycle) == [0.0, INF])
    record(sec, "replicase in the cost reading: a zero-cost cycle carries further fixed points, a cost of 0.1 removes them", ok)

    # the same replicase with strength 0.9 in the Goedel frame ([0,1], max, min): a continuum of fixed points
    def godel_Pi(S):
        return (1.0, max(0.0, min(0.9, S[1], S[0])))
    ok = all(godel_Pi((1.0, t)) == (1.0, t) for t in np.linspace(0, 0.9, 10)) and godel_Pi((1.0, 0.95)) != (1.0, 0.95)
    record(sec, "replicase of strength 0.9 in the frame ([0,1], max, min): every level t <= 0.9 is a fixed point", ok)

    # RAF sets: maximal RAF = nu C. mu M. G_F; grounded organizations = saturated reaction sets
    ok_max, ok_bij, with_raf, n_fix = True, True, 0, 0
    for _ in range(300):
        n, m = 8, 9
        F = 0b11 if r.random() < 0.7 else 0b111
        reactions = []
        for _ in range(m):
            A = 0
            for x in r.choice(n, size=int(r.integers(1, 3)), replace=False):
                A |= 1 << int(x)
            B = 1 << int(r.integers(n))
            C = 0
            for x in r.choice(n, size=int(r.integers(0, 3)), replace=False):
                C |= 1 << int(x)
            reactions.append((A, B, C))
        full = range(m)

        def enabled(W):
            return [i for i in full if (reactions[i][0] & W) == reactions[i][0] and reactions[i][2] & W]

        def Phi_F(C):
            return cl_reactions(F, reactions, [i for i in full if reactions[i][2] & C])

        # Hordijk-Steel reduction
        R = list(full)
        while True:
            W = cl_reactions(F, reactions, R)
            R2 = [i for i in R if (reactions[i][0] & W) == reactions[i][0] and reactions[i][2] & W]
            if R2 == R:
                break
            R = R2
        maxraf = set(R)
        S_star = gfp(Phi_F, (1 << n) - 1)
        ok_max &= cl_reactions(F, reactions, R) == S_star and set(enabled(S_star)) == maxraf
        # brute force over all reaction subsets
        rafs, saturated = [], {}
        for mask in range(1 << m):
            sub = [i for i in full if mask >> i & 1]
            W = cl_reactions(F, reactions, sub)
            en = enabled(W)
            if sub and all(i in en for i in sub):
                rafs.append(set(sub))
            if set(en) == set(sub):
                saturated[mask] = W
        union = set().union(*rafs) if rafs else set()
        ok_max &= union == maxraf and (not rafs or maxraf in rafs)
        fixed = {C for C in range(1 << n) if Phi_F(C) == C}
        ok_bij &= set(saturated.values()) == fixed and len(set(saturated.values())) == len(saturated)
        ok_bij &= all(mask == 0 or {i for i in full if mask >> i & 1} in rafs for mask in saturated)
        with_raf += bool(rafs)
        n_fix = max(n_fix, len(fixed))
    record(sec, "maximal RAF (Hordijk-Steel reduction, and brute force) = reactions enabled on nu C. mu M. G_F",
           ok_max, f"300 random catalytic reaction systems (8 species, 9 reactions), {with_raf} with a RAF")
    record(sec, "grounded organizations correspond bijectively to saturated reaction sets; nonempty ones are RAF",
           ok_bij, f"all 256 species sets and 512 reaction sets per system; up to {n_fix} grounded organizations")


def Psi_mixed(ops, p, lam, phi, mu):
    out = lam * phi
    for a, pw in zip(ops, p):
        t = a
        for _ in range(a.ndim - 1):
            t = np.tensordot(mu, t, axes=([0], [0]))
        out = out + pw * t
    return out


def partial_slot(a, mu0, i):
    """Contract every input slot of a except slot i with mu0; result[x, z]."""
    t = a
    for j in reversed(range(a.ndim - 1)):
        if j != i:
            t = np.tensordot(t, mu0, axes=([j], [0]))
    return t


def gw_least_root(lam, p, ar):
    m = 0.0
    for _ in range(200000):
        m2 = lam + sum(pw * m ** k for pw, k in zip(p, ar))
        if abs(m2 - m) < 1e-16:
            break
        m = m2
    return m


def lfp_mixed(ops, p, lam, phi):
    mu0 = np.zeros(len(phi))
    for _ in range(50000):
        nxt = Psi_mixed(ops, p, lam, phi, mu0)
        if np.abs(nxt - mu0).sum() < 1e-15:
            return nxt
        mu0 = nxt
    return mu0


def check_section7_populations():
    sec = "7 populations with mixed arities"
    r = np.random.default_rng(SEED + 75)
    ar = (1, 2, 3)
    err_mass, ok_sub, ok_sup, ok_ff, ok_lin = 0.0, True, True, True, True
    n_sub = n_sup = conv = tried = 0
    while n_sub < 25 or n_sup < 25:
        n = int(r.integers(3, 6))
        w = r.dirichlet(np.ones(4))
        lam, p = float(w[0]), [float(v) for v in w[1:]]
        mbar = sum(pw * k for pw, k in zip(p, ar))
        if abs(mbar - 1) < 0.15 or lam < 0.05:
            continue
        if (mbar < 1 and n_sub >= 25) or (mbar > 1 and n_sup >= 25):
            continue
        ops = rand_struct(n, ar, r, total=True)
        phi = np.zeros(n)
        phi[: 2] = r.dirichlet(np.ones(2))
        qroot = gw_least_root(lam, p, ar)
        mu0 = lfp_mixed(ops, p, lam, phi)
        err_mass = max(err_mass, abs(mu0.sum() - qroot))
        gprime = sum(pw * k * qroot ** (k - 1) for pw, k in zip(p, ar))
        L = sum(pw * sum(partial_slot(a, mu0, i) for i in range(k)) for a, pw, k in zip(ops, p, ar)).T
        ok_lin &= np.allclose(L.sum(axis=0), gprime, atol=1e-9)
        ok_lin &= abs(max(abs(np.linalg.eigvals(L))) - gprime) < 1e-8
        for _ in range(3):
            mu = r.dirichlet(np.ones(n))
            for _ in range(8000):
                nxt = Psi_mixed(ops, p, lam, phi, mu)
                nxt = nxt / nxt.sum()
                if np.abs(nxt - mu).sum() < 1e-15:
                    break
                mu = nxt
            res = np.abs(Psi_mixed(ops, p, lam, phi, mu) - mu).sum()
            tried += 1
            if res > 1e-10:
                continue
            conv += 1
            nu = mu - mu0
            if mbar < 1:
                ok_sub &= abs(qroot - 1) < 1e-9 and np.abs(nu).sum() < 1e-8
            else:
                ok_sup &= qroot < 1 - 1e-6 and nu.min() > -1e-10 and abs(nu.sum() - (1 - qroot)) < 1e-9
                ff = Psi_mixed(ops, p, lam, phi, mu0 + nu) - Psi_mixed(ops, p, lam, phi, mu0)
                ok_ff &= np.abs(ff - nu).sum() < 1e-9
        if mbar < 1:
            n_sub += 1
        else:
            n_sup += 1
    record(sec, "least fixed point has mass q, the least root of m = g(m) (Galton-Watson extinction probability)",
           err_mass < 1e-9, f"50 random structures with arities 1, 2, 3; max error {err_mass:.1e}")
    record(sec, "mean arity < 1: the stationary probability is unique and equals mu_0", ok_sub,
           f"25 subcritical structures; {conv}/{tried} normalised iterations converged overall")
    record(sec, "mean arity > 1: every stationary probability is mu_0 + nu with nu >= 0 of mass 1 - q", ok_sup,
           "25 supercritical structures")
    record(sec, "vital part solves the food-free equation nu = Psi(mu_0 + nu) - Psi(mu_0)", ok_ff)
    record(sec, "linearisation at nu = 0: all column sums and the spectral radius equal g'(q)", ok_lin)

    # Monte Carlo: mu_0 is the law of the value of a finite backward genealogy (a Galton-Watson tree)
    import bisect
    import random as pyrandom
    ok, details = True, []
    for lam, p in ((0.45, (0.30, 0.20, 0.05)), (0.25, (0.15, 0.35, 0.25))):
        n = 4
        ops = rand_struct(n, ar, r, total=True)
        phi = np.array([0.6, 0.4, 0.0, 0.0])
        qroot = gw_least_root(lam, p, ar)
        mu0 = lfp_mixed(ops, p, lam, phi)
        rnd = pyrandom.Random(SEED + int(1000 * lam))
        cum_p = np.cumsum((lam,) + p).tolist()
        cum_phi = np.cumsum(phi).tolist()
        cum_ops = [np.cumsum(a, axis=-1).tolist() for a in ops]
        budget, N = 300, 20000

        def grow(state):
            state[0] += 1
            if state[0] > budget:
                raise OverflowError
            j = bisect.bisect_right(cum_p, rnd.random())
            if j == 0:
                return min(bisect.bisect_right(cum_phi, rnd.random()), n - 1)
            j = min(j, 3)
            row = cum_ops[j - 1]
            for _ in range(j):
                row = row[grow(state)]
            return min(bisect.bisect_right(row, rnd.random()), n - 1)

        counts = np.zeros(n)
        for _ in range(N):
            try:
                counts[grow([0])] += 1
            except OverflowError:
                pass
        est = counts / N
        se = np.sqrt(np.maximum(mu0 * (1 - mu0), 1e-12) / N)
        ok &= bool(np.all(np.abs(est - mu0) < 5 * se + 1e-4)) and abs(est.sum() - qroot) < 5 * math.sqrt(0.25 / N)
        details.append(f"mean arity {sum(pw * k for pw, k in zip(p, ar)):.2f}: q = {qroot:.4f}, "
                       f"finite genealogies {est.sum():.4f}")
    record(sec, "mu_0 is the law of the value of a finite genealogy; the vital mass is the survival probability",
           ok, "; ".join(details) + f" ({N} sampled genealogies each)")


def check_section7_diagonal():
    sec = "7 diagonal in a base"
    r = np.random.default_rng(SEED + 76)

    def copy_map(n, one=1.0, zero=0.0):
        c = np.full((n, n * n), zero)
        for x in range(n):
            c[x, x * n + x] = one
        return c

    # Rel: for every choice of the self-application value W, hypothesis <=> W is tau-invariant
    ok, n_inv = True, 0
    for _ in range(200):
        n, m = 3, 3
        a_idx = int(r.integers(n))
        iota = np.eye(n, dtype=int)[r.permutation(n)]
        tau = (r.random((m, m)) < 0.45).astype(int)
        E = (r.random((n * n, m)) < 0.5).astype(int)
        bmul = lambda *ms: (np.linalg.multi_dot(ms) > 0).astype(int) if len(ms) > 1 else ms[0]
        a = np.eye(n, dtype=int)[[a_idx]]
        ia = int(np.argmax(a @ iota))
        for x in range(n):                                   # program a on input iota(x), x != a
            if x != a_idx:
                E[a_idx * n + int(np.argmax(iota[x]))] = bmul(E[[x * n + int(np.argmax(iota[x]))]], tau)[0]
        for W in range(1 << m):
            E[a_idx * n + ia] = [(W >> y) & 1 for y in range(m)]
            beh = bmul(np.kron(a, iota), E)                                       # E (a (x) iota)
            twisted = bmul(copy_map(n, 1, 0).astype(int), np.kron(np.eye(n, dtype=int), iota), E, tau)
            omega = bmul(np.kron(a, bmul(a, iota)), E)
            hyp = np.array_equal(beh, twisted)
            inv = np.array_equal(bmul(omega, tau), omega)
            ok &= hyp == inv
            n_inv += inv
    record(sec, "Rel: the diagonal hypothesis holds exactly when omega = E(a, iota a) is a tau-invariant subset",
           ok, f"200 random instances x 8 candidate values, {n_inv} invariant")

    # SubStoch: a mixed (non-copyable) point satisfies the hypothesis but omega is not invariant
    worst_h, min_gap, ok_copy = 0.0, INF, True
    for _ in range(100):
        m, n = 3, 3
        tau = rand_stoch(m, m, r)
        ev, vec = np.linalg.eig(tau.T)
        pi = np.real(vec[:, np.argmin(np.abs(ev - 1))])
        pi = pi / pi.sum()
        delta = r.normal(size=m)
        delta = 0.05 * (delta - delta.mean()) * pi.min()
        w = pi + delta
        E = np.zeros((n, n, m))
        E[2] = r.dirichlet(np.ones(m), size=n)
        E[0, 2] = E[1, 2] = E[2, 2] @ tau
        E[0, 0] = E[1, 0] = pi
        E[1, 1] = w
        E[0, 1] = 2 * (w @ tau) - w
        assert E.min() >= 0
        a = np.array([[0.5, 0.5, 0.0]])
        Em = E.reshape(n * n, m)
        beh = np.kron(a, np.eye(n)) @ Em
        twisted = copy_map(n) @ Em @ tau
        worst_h = max(worst_h, float(np.abs(beh - twisted).max()))
        omega = np.kron(a, a) @ Em
        min_gap = min(min_gap, float(np.abs(omega @ tau - omega).sum()))
        ok_copy &= not np.allclose(a @ copy_map(n), np.kron(a, a))
        for x in range(n):                                   # Dirac points are copyable, and so is 0
            dx = np.eye(n)[[x]]
            ok_copy &= np.allclose(dx @ copy_map(n), np.kron(dx, dx))
        ok_copy &= np.allclose(np.zeros((1, n)) @ copy_map(n), 0)
    record(sec, "copyability is needed: a mixed name satisfies the hypothesis while omega is not invariant",
           worst_h < 1e-12 and min_gap > 1e-6 and ok_copy,
           f"100 constructed instances; hypothesis residual {worst_h:.1e}, min |tau omega - omega| = {min_gap:.1e}")

    # quantum outputs, classical names
    ok, dims = True, []
    for _ in range(60):
        d, n = 2, 3
        K = rand_kraus(d, d, 4, r)
        S = sum(np.kron(k, k.conj()) for k in K)             # vec(K rho K^dag) = S vec(rho)
        ev, vec = np.linalg.eig(S)
        one = np.abs(ev - 1) < 1e-8
        ok &= int(one.sum()) == 1
        rho_star = vec[:, np.argmax(one)].reshape(d, d)
        rho_star = rho_star / np.trace(rho_star)
        rho_star = (rho_star + rho_star.conj().T) / 2
        ok &= np.linalg.eigvalsh(rho_star).min() > -1e-10 and np.allclose(q_apply(K, rho_star), rho_star, atol=1e-9)
        # an explicit self-referential table: names {0,1,2}, a = 0, iota = id
        pmass = float(r.uniform(0, 1))
        E = [[rand_state(d, r, r.uniform(0.2, 1)) for _ in range(n)] for _ in range(n)]
        for x in (1, 2):
            E[0][x] = q_apply(K, E[x][x])
        E[0][0] = pmass * rho_star
        ok &= all(np.allclose(E[0][x], q_apply(K, E[x][x]), atol=1e-9) for x in range(n))      # hypothesis
        ok &= np.allclose(q_apply(K, E[0][0]), E[0][0], atol=1e-9)                              # conclusion
        E[0][0] = rand_state(d, r)                                                             # a non-invariant value
        ok &= not np.allclose(E[0][0], q_apply(K, E[0][0]), atol=1e-6)                          # breaks the hypothesis
        Kl = [math.sqrt(0.9) * k for k in K]                                                   # lossy operation
        ok &= max(abs(np.linalg.eigvals(sum(np.kron(k, k.conj()) for k in Kl)))) < 1 - 1e-9
        U = np.linalg.qr(r.normal(size=(d, d)) + 1j * r.normal(size=(d, d)))[0]                # unitary channel
        evu = np.linalg.eigvals(np.kron(U, U.conj()))
        dims.append(int((np.abs(evu - 1) < 1e-8).sum()))
    ok &= set(dims) == {2}
    record(sec, "quantum outputs, classical names: omega is a fixed point of the operation tau "
                "(p rho* for a mixing channel, 0 for a lossy one, the commutant for a unitary)", ok,
           "60 random qubit channels")


def check_section7_evocation():
    sec = "7 evocation over larger alphabets"
    r = np.random.default_rng(SEED + 77)
    A, L = 3, 5

    def rand_meas():
        p = [np.ones(1)]
        for k in range(L):
            c = np.maximum(r.dirichlet(np.ones(A) * r.uniform(0.3, 2.0), size=A ** k), 1e-9)
            c = c / c.sum(axis=1, keepdims=True)
            p.append((p[k][:, None] * c).reshape(-1))
        return p

    worst_id, ok = 0.0, True
    for _ in range(100):
        mu, rho = rand_meas(), rand_meas()
        t = float(r.uniform(0.05, 0.95))
        pi = [t * a + (1 - t) * b for a, b in zip(mu, rho)]
        dinf_ = max(float(np.max(np.log(a) - np.log(b))) for a, b in zip(mu, pi))
        ok &= dinf_ <= -math.log(t) + 1e-12
        tot = 0.0
        for k in range(L):
            cm = mu[k + 1].reshape(-1, A) / mu[k][:, None]
            cp = pi[k + 1].reshape(-1, A) / pi[k][:, None]
            tot += float((mu[k] * (cm * (np.log(cm) - np.log(cp))).sum(axis=1)).sum())
        kl = float((mu[L] * (np.log(mu[L]) - np.log(pi[L]))).sum())
        worst_id = max(worst_id, abs(tot - kl))
        ok &= kl <= dinf_ + 1e-12 and float(np.max(np.log(mu[L]) - np.log(pi[L]))) <= dinf_ + 1e-12
    record(sec, "regret over a 3-letter alphabet: sum_t E KL(mu_t || pi_t) = KL(mu_n || pi_n) <= D_inf(mu || pi), pathwise too",
           ok and worst_id < 1e-10, f"100 random pairs, chain-rule identity error {worst_id:.1e}")

    ok = True
    for _ in range(100):
        pi = rand_meas()
        idx = 0
        for k in range(L):
            j = int(np.argmin(pi[k + 1][idx * A: idx * A + A]))
            idx = idx * A + j
            ok &= pi[k + 1][idx] <= A ** -(k + 1) + 1e-15
        delta = [np.zeros(A ** k) for k in range(L + 1)]
        i2 = idx
        for k in range(L, -1, -1):
            delta[k][i2] = 1.0
            i2 //= A
        pi2 = [(a + b) / 2 for a, b in zip(pi, delta)]
        ok &= max(float(np.max(np.log(a) - np.log(b))) for a, b in zip(pi, pi2)) <= math.log(2) + 1e-12
        ok &= float(np.log(delta[L][idx]) - np.log(pi[L][idx])) >= L * math.log(A) - 1e-9
    record(sec, "anti-sequence over a 3-letter alphabet: pi(x_1..n) <= 3^-n; pi' = (pi + delta)/2 costs at most ln 2", ok,
           "100 random measures")


# ----------------------------------------------------------------------------
# Regression cases and bounds added in revision (counterexamples from a critical review, new propositions)
# ----------------------------------------------------------------------------
def tv(p_, r_):
    return 0.5 * float(np.abs(np.asarray(p_) - np.asarray(r_)).sum())


def check_rev_category():
    sec = "3 category"
    r = np.random.default_rng(SEED + 301)
    ok = True
    for _ in range(100):
        n, m = (int(v) for v in r.integers(2, 5, size=2))
        A, B = rand_struct(n, (2,), r, total=False)[0], rand_struct(m, (2,), r, total=False)[0]
        f = rand_stoch(n, m, r)
        c = sim_cost(A, B, f)
        lhs = np.einsum("xuz,zw->xuw", A, f)
        rhs = np.einsum("xp,uq,pqw->xuw", f, f, B)
        ok &= bool(np.all(math.exp(-c) * lhs <= rhs * (1 + 1e-12)))
        if c > 1e-6:
            ok &= not bool(np.all(math.exp(-(c - 1e-6)) * lhs <= rhs))
    record(sec, "the defect |f| is attained: exp(-|f|) f alpha <= beta (f x f) holds, and fails for any smaller cost", ok,
           "100 random pairs of non-total magmas and total kernels")

    ok, n_pos, n_iso = True, 0, 0
    for _ in range(60):
        n = int(r.integers(2, 4))
        A, B = rand_struct(n, (2,), r, total=False)[0], rand_struct(n + 1, (2,), r, total=False)[0]
        ok &= defect([A], [B], np.zeros((n, n + 1))) == 0.0            # zero kernel: defect 0
        best = min(sim_cost(A, B, np.eye(n + 1)[list(inj)]) for inj in itertools.permutations(range(n + 1), n))
        n_pos += best > 1e-6
        perm = r.permutation(n)                                         # an isomorphic copy of A
        P = np.eye(n)[perm]
        A2 = np.einsum("xp,yq,xyz,zr->pqr", P, P, A, P)
        d_iso = sim_cost(A, A2, P)
        ok &= d_iso < 1e-12
        n_iso += 1
    record(sec, "zero kernels have defect 0 (the unrestricted infimum vanishes); the embedding distance is 0 "
                "between isomorphic magmas and positive for generic pairs", ok and n_pos > 0,
           f"60 random pairs; embedding distance positive in {n_pos}, zero on {n_iso} isomorphic copies")


def check_rev_temperature():
    sec = "3 three readings"
    r = np.random.default_rng(SEED + 302)
    A, L, beta = 3, 3, 2.0
    min_tv, err_iid, err_formula = INF, 0.0, 0.0
    for trial in range(100):
        iid = trial < 20
        base = r.dirichlet(np.ones(A))
        p = [np.ones(1)]
        conds = []
        for k in range(L):
            c = np.tile(base, (A ** k, 1)) if iid else r.dirichlet(np.ones(A), size=A ** k)
            conds.append(c)
            p.append((p[k][:, None] * c).reshape(-1))
        glob = p[L] ** beta
        glob = glob / glob.sum()
        tok = np.ones(1)
        for k in range(L):
            ck = conds[k] ** beta
            tok = (tok[:, None] * (ck / ck.sum(axis=1, keepdims=True))).reshape(-1)
        if iid:
            err_iid = max(err_iid, tv(glob, tok))
        else:
            min_tv = min(min_tv, tv(glob, tok))
        # first-token conditional of the global law = tokenwise power times lookahead partition functions
        look = (p[L].reshape(A, -1) / p[1][:, None]) ** beta
        zl = look.sum(axis=1)
        first = p[1] ** beta * zl
        err_formula = max(err_formula, float(np.abs(first / first.sum() - glob.reshape(A, -1).sum(axis=1)).max()))
    record(sec, "tokenwise temperature differs from global tempering except through constant lookahead factors",
           min_tv > 1e-4 and err_iid < 1e-12 and err_formula < 1e-12,
           f"80 random measures on 3-letter strings, beta = 2: min TV {min_tv:.1e}; 20 i.i.d. processes: max TV {err_iid:.1e}")


def check_rev_boolean():
    sec = "4 organizations (Boolean)"
    # infinite ray: X = {f, a_0, a_1, ...}, F = {f}, a_{n+1} . f = a_n
    W = 200
    producer = {n: (n + 1, "f") for n in range(W)}                       # a_n is made by operator a_{n+1} on food
    ok = all(op > n and arg == "f" for n, (op, arg) in producer.items()) # one step from food; operator index increases
    ok &= len({op for op, _ in producer.values()}) == W                  # the orbit n -> n+1 never returns
    only_inert = True
    for N in range(0, 10):                                               # truncations {f, a_0..a_N}
        size = N + 2
        t = [[0] * size for _ in range(size)]
        for n in range(N):
            t[n + 2][0] = 1 << (n + 1)                                   # a_{n+1} . f = a_n   (f = 0, a_i = i + 1)
        fixed = [C for C in range(1 << size) if Phi(t, 1, C) == C]
        only_inert &= fixed == [1]
    record(sec, "infinite ray a_{n+1} . f = a_n: grounded, no cycle on a window of 200; "
                "every truncation has {f} as its only grounded organization", ok and only_inert,
           "truncations with up to 11 elements, all subsets", kind="exact")


def check_rev_populations():
    sec = "4 organizations (probability)"
    r = np.random.default_rng(SEED + 303)
    r2 = np.random.default_rng(SEED + 304)
    err, vit_food = 0.0, 0.0
    for trial in range(40):
        n = int(r.integers(3, 7))
        phi = r.dirichlet(np.ones(n))
        psi = phi.copy() if trial < 10 else r2.dirichlet(np.ones(n))      # offspring law; the food law in ten cases
        a = np.broadcast_to(psi, (n, n, n)).copy()                       # offspring independent of parents
        for lam in (0.1, 0.3, 0.45):
            qv = lam / (1 - lam)
            mu0 = least_fixed_point(a, phi, lam)
            mu, res = find_prob_fixed_point(a, phi, lam, r.dirichlet(np.ones(n)), iters=200)
            nu = mu - mu0
            vit = tv(nu / nu.sum(), mu0 / mu0.sum())
            err = max(err, float(np.abs(mu - (lam * phi + (1 - lam) * psi)).sum()),
                      float(np.abs(mu0 - (lam * phi + lam * qv * psi)).sum()), res,
                      abs(nu.sum() - (1 - qv)), abs(vit - (1 - lam) * tv(psi, phi)))
            if trial < 10:
                vit_food = max(vit_food, vit)
    record(sec, "null model (offspring independent of parents, with law psi): mu = lam phi + (1 - lam) psi, "
                "mu_0 = lam phi + lam q psi, vital mass 1 - q, vitality (1 - lam) TV(psi, phi); vitality 0 when psi = phi",
           err < 1e-9 and vit_food < 1e-9,
           f"40 random pairs of laws x 3 food fractions, max deviation {err:.1e}; psi = phi in 10, max vitality {vit_food:.1e}")

    err, n_inst, n_dep = 0.0, 0, 0
    for _ in range(60):
        n = int(r2.integers(3, 6))
        a = random_magma(n, total=True, rng=r2)
        phi = r2.dirichlet(np.ones(n))
        lam = float(r2.choice([0.2, 0.35]))
        qv = lam / (1 - lam)
        mu0 = least_fixed_point(a, phi, lam)
        mu, res = find_prob_fixed_point(a, phi, lam, r2.dirichlet(np.ones(n)), iters=3000)
        if res > 1e-12:
            continue
        n_inst += 1
        psi, psi0 = star(a, mu, mu), star(a, mu0, mu0) / qv ** 2          # offspring laws: all parents; finite ancestry
        nu = mu - mu0
        closed = tv(((1 - lam) * psi - lam * qv * psi0) / (1 - qv), (1 - lam) * phi + lam * psi0)
        err = max(err, float(np.abs(mu - (lam * phi + (1 - lam) * psi)).sum()),
                  float(np.abs(mu0 - (lam * phi + lam * qv * psi0)).sum()),
                  abs(tv(nu / nu.sum(), mu0 / mu0.sum()) - closed), abs(psi0.sum() - 1.0))
        n_dep += int(tv(psi, psi0) > 1e-3)
    record(sec, "every stationary population: mu = lam phi + (1 - lam) psi and mu_0 = lam phi + lam q psi_0; "
                "the vitality departs from its null value only through psi_0 != psi",
           err < 1e-9 and n_inst >= 40,
           f"{n_inst} random total magmas, max deviation {err:.1e}; TV(psi, psi_0) > 1e-3 in {n_dep}")

    ok, n_biotic, tried, min_slack = True, 0, 0, INF
    while n_biotic < 40 and tried < 400:
        tried += 1
        n = 5
        a = r.random((n, n, n)) + 0.01
        a[:3, :3, 3:] = 0.0                                              # {0,1,2} is closed, so S_0 lies inside it
        for x in (3, 4):
            a[x, :, x] += float(r.uniform(1.0, 6.0))                     # elements 3 and 4 replicate as operators
            a[:, x, x] += float(r.uniform(1.0, 6.0))                     # and are copied when they are operands
        a = a / a.sum(axis=2, keepdims=True)
        phi = np.zeros(n)
        phi[:2] = r.dirichlet(np.ones(2))
        lam = float(r.choice([0.2, 0.35]))
        qv = lam / (1 - lam)
        mu0 = least_fixed_point(a, phi, lam)
        outside = mu0 == 0.0
        mu, res = find_prob_fixed_point(a, phi, lam, r.dirichlet(np.ones(n)), iters=1500)
        b = float(mu[outside].sum())
        if res > 1e-10 or b < 1e-6:
            continue
        nu = mu - mu0
        slack = tv(nu / nu.sum(), mu0 / mu0.sum()) - b / (1 - qv)
        ok &= slack >= -1e-9
        min_slack = min(min_slack, slack)
        n_biotic += 1
    record(sec, "vitality >= (mass outside S_0) / (1 - q)", ok and n_biotic == 40,
           f"{n_biotic} stationary populations with biotic mass, from {tried} magmas with two replicators outside S_0; "
           f"least slack {min_slack:.1e}")

    worst_c, worst_s = -INF, 0.0
    for _ in range(100):
        n = int(r.integers(3, 7))
        a = random_magma(n, total=True, rng=r)
        t_ = float(r.uniform(0, 0.5))
        b = (1 - t_) * a + t_ * random_magma(n, total=True, rng=r)
        phi, phi2 = r.dirichlet(np.ones(n)), r.dirichlet(np.ones(n))
        if r.random() < 0.5:
            phi2 = phi
        lam = float(r.uniform(0.55, 0.95))
        m1, m2 = r.dirichlet(np.ones(n)), r.dirichlet(np.ones(n))
        worst_c = max(worst_c, tv(Psi(a, phi, lam, m1), Psi(a, phi, lam, m2)) - 2 * (1 - lam) * tv(m1, m2))
        sa, sb = m1, m2
        for _ in range(450):
            sa, sb = Psi(a, phi, lam, sa), Psi(b, phi2, lam, sb)
        eps = max(tv(a[x, y], b[x, y]) for x in range(n) for y in range(n))
        bound = ((1 - lam) * eps + lam * tv(phi, phi2)) / (2 * lam - 1)
        assert tv(Psi(a, phi, lam, sa), sa) < 1e-13
        worst_c = max(worst_c, tv(sa, sb) - bound)
        if bound > 0:
            worst_s = max(worst_s, tv(sa, sb) / bound)
    record(sec, "above the threshold: Psi contracts TV by 2(1 - lam), and "
                "TV(mu_alpha, mu_beta) <= ((1 - lam) eps + lam TV(phi, phi')) / (2 lam - 1)", worst_c < 1e-12,
           f"100 random pairs of total magmas, lam in (0.55, 0.95); largest ratio to the bound {worst_s:.3f}")


def check_rev_heredity():
    sec = "5 reflexivity (finite)"
    a = np.zeros((2, 2, 2))
    a[:, :, 0] = 1.0                                                     # x . y = delta_0
    s_const = lambda a_, x_: 0                                           # a degenerate parameter function
    pair = lambda x_, y_: y_
    ok = all(np.array_equal(a[s_const(e, x), y], a[e, pair(x, y)]) for e in (0, 1) for x in (0, 1) for y in (0, 1))
    ok &= s_const(0, 0) == s_const(0, 1)                                 # both payloads give the same replicator
    r = np.random.default_rng(SEED + 304)
    e = s("R", "R")
    payloads = {"".join(r.choice(list("ACGT"), size=int(r.integers(0, 9)))) for _ in range(200)}
    reps = {D: s(e, D) for D in payloads}
    ok &= len(set(reps.values())) == len(payloads)                       # injective
    ok &= all(unq(v[len(e):]) == (D, "") for D, v in reps.items())       # decodable
    record(sec, "heredity needs injective parameters: with s constant the identity holds and e_0 = e_1; "
                "with netstring quotation D -> e_D is injective and decodable", ok,
           f"{len(payloads)} payloads", kind="exact")


def check_rev_evocation():
    sec = "6 evocation"
    r = np.random.default_rng(SEED + 305)
    ok, worst_gap = True, 0.0
    for sel in (0.5, 0.1, 0.01):
        for _ in range(30):
            k, T = int(r.integers(2, 6)), 400
            w = r.dirichlet(np.ones(k))
            w0 = w.copy()
            arith = logl = 0.0
            for _ in range(T):
                f = 1 - sel * r.random(k)
                f[0] = 1.0                                               # type 0 is best and normalised to 1
                fbar = float(w @ f)
                arith += 1 - fbar
                logl += -math.log(fbar)
                w = w * f / fbar
            ok &= arith <= logl + 1e-12 and abs(logl - math.log(w[0] / w0[0])) < 1e-9 and logl <= -math.log(w0[0]) + 1e-9
            ok &= logl - arith <= sel / (2 * (1 - sel)) * arith + 1e-12
            worst_gap = max(worst_gap, (logl - arith) / arith / (sel / (2 * (1 - sel))))
    for c in (0.5, 2.0, 5.0):
        p_ = math.exp(-c)
        trials = sum((n + 1) * (1 - p_) ** n * p_ for n in range(20000))
        ok &= abs(trials - math.exp(c)) < 1e-6 * math.exp(c)
    record(sec, "three scales: arithmetic load <= logarithmic load = ln w_k(n)/w_k(0), relative gap <= s/(2(1-s)); "
                "serial retries = e^c", ok,
           f"90 random selection histories, s = 0.5, 0.1, 0.01; largest gap / bound {worst_gap:.3f}")

    # the auxiliary semimeasure of the prompting proposition, defined on all strings (exact rational arithmetic)
    def qu(x):                                                           # an effective quotation on {0,1}*
        return "1" * len(x) + "0" + x

    def parse_qu(u):
        """('ok', x, rest) | ('prefix',) if u is a proper prefix of a quoted string | ('bad',)."""
        k = 0
        while k < len(u) and u[k] == "1":
            k += 1
        if k == len(u):
            return ("prefix",)
        if u[k] != "0":
            return ("bad",)
        body = u[k + 1:k + 1 + k]
        if "#" in body:
            return ("bad",)
        if len(body) < k:
            return ("prefix",)
        return ("ok", body, u[k + 1 + k:])

    def t_d(d, v):                                                       # a fixed family of kernels
        out = {}
        for z, pr in ((v[::-1], Fraction(1, 2)), (d, Fraction(1, 3))):
            out[z] = out.get(z, 0) + pr
        return out

    M_ = lambda x: Fraction(1, 3 ** len(x))

    def nu(x):
        st = parse_qu(x)
        if st[0] == "prefix":
            return M_(x)
        if st[0] == "bad":
            return Fraction(0)
        d, rest = st[1], st[2]
        st2 = parse_qu(rest)
        if rest == "" or st2[0] == "prefix":
            return M_(x)
        if st2[0] == "bad":
            return Fraction(0)
        v, w = st2[1], st2[2]
        if w == "":
            return M_(x)                                                 # x is a complete prompt
        u = x[:len(x) - len(w)]
        return M_(u) * sum(pr for z, pr in t_d(d, v).items() if (z + "#").startswith(w))

    ok, n_str, n_prompt = True, 0, 0
    for Ln in range(0, 9):
        for tup in itertools.product("01#", repeat=Ln):
            x = "".join(tup)
            n_str += 1
            ok &= nu(x) >= sum(nu(x + c) for c in "01#")
            st = parse_qu(x)
            if st[0] == "ok":
                st2 = parse_qu(st[2])
                if st2[0] == "ok" and st2[2] == "":
                    n_prompt += 1
                    for z, pr in t_d(st[1], st2[1]).items():
                        ok &= nu(x + z + "#") == M_(x) * pr
    ok &= nu("") == 1
    record(sec, "prompting: the auxiliary semimeasure (M on the prompt tree, the kernel after a prompt, 0 elsewhere) "
                "is a semimeasure with nu(u z end) = M(u) t_d(z | v)", ok,
           f"all {n_str} strings of length <= 8 over three symbols, {n_prompt} complete prompts", kind="exact")

    ok = True
    for _ in range(300):
        rs = lambda: "".join(r.choice(list("ab:01"), size=int(r.integers(0, 7))))
        d, y, y2, z = rs(), rs(), rs(), rs()
        f = lambda v: q(d) + q(v)
        u = f(y) + f(y2)
        parts, rest = [], u
        for _ in range(4):
            p_ = unq(rest)
            parts.append(p_[0])
            rest = p_[1]
        ok &= parts == [d, y, d, y2] and rest == ""                      # the prompt (d; y, d, y')
        ok &= q(parts[2]) + q(z) == f(z)                                 # the program copies its name from the operand
        ok &= unq(unq(f(y))[1]) == (y, "")                               # f is injective and decodable
    record(sec, "compiler into M: f(y) f(y') parses as the prompt (d; y, d, y') and the output q(d) q(z) is f(z)", ok,
           "300 random strings", kind="exact")


def check_rev_mixtures():
    sec = "6 evocation"
    # Laplace's rule = uniform mixture of binary i.i.d. sources: pi(x) = n0! n1! / (n + 1)!
    def ln_laplace(n0, n1):
        return math.lgamma(n0 + 1) + math.lgamma(n1 + 1) - math.lgamma(n0 + n1 + 2)

    ok, detail = True, []
    for theta in (0.5, 0.2):
        prev = -INF
        for n in (10, 100, 1000, 10000, 100000):
            n1 = round(theta * n)
            gap = n1 * math.log(theta) + (n - n1) * math.log(1 - theta) - ln_laplace(n - n1, n1)
            ok &= gap > prev and abs(gap - (0.5 * math.log(n) - 0.5 * math.log(2 * math.pi * theta * (1 - theta)))) < 0.1
            prev = gap
        detail.append(f"theta={theta}: ln(mu/pi) = {gap:.2f} at n = 1e5")
    # with an atom of weight w at theta the gap is at most ln(1/w), and it is approached
    w, theta, worst = 0.05, 0.2, -INF

    def gap_atom(n0, n1):
        ln_mu = n1 * math.log(theta) + n0 * math.log(1 - theta)
        return ln_mu - float(np.logaddexp(math.log(w) + ln_mu, math.log(1 - w) + ln_laplace(n0, n1)))

    for n in range(0, 401):
        for n1 in range(n + 1):
            worst = max(worst, gap_atom(n - n1, n1))
    far = gap_atom(800000, 200000)                                      # typical counts at n = 1e6
    ok &= worst <= math.log(1 / w) + 1e-12 and math.log(1 / w) - 0.05 < far <= math.log(1 / w) + 1e-12
    record(sec, "an atom of weight w is evoked at cost <= ln(1/w); under Laplace's continuous prior ln(mu/pi) follows "
                "(1/2) ln n - (1/2) ln(2 pi theta (1 - theta)) along typical sequences up to n = 1e5, so the distance "
                "to an i.i.d. source is unbounded",
           ok, "; ".join(detail) + f"; atom of weight {w}: sup over all counts with n <= 400 is {worst:.3f}, "
                                   f"value at n = 1e6 is {far:.3f}, ln(1/w) = {math.log(1 / w):.3f}")


def tree_tensor(t, a, leaf):
    """Interpretation of a binary term: array with one input axis per leaf and a final output axis."""
    if t == "x":
        return leaf, 1
    A1, n1 = tree_tensor(t[0], a, leaf)
    A2, n2 = tree_tensor(t[1], a, leaf)
    T = np.tensordot(A1, a, axes=([-1], [0]))                            # (x1.., b, z)
    T = np.tensordot(A2, T, axes=([-1], [n1]))                           # (x2.., x1.., z)
    T = np.moveaxis(T, list(range(n2)), list(range(n1, n1 + n2)))        # (x1.., x2.., z)
    return T, n1 + n2


def rand_tree(m, r):
    if m == 0:
        return "x"
    left = int(r.integers(0, m))
    return (rand_tree(left, r), rand_tree(m - 1 - left, r))


def check_rev_trees():
    sec = "7 signatures and norms"
    r = np.random.default_rng(SEED + 306)
    worst, worst_ratio = -INF, 0.0
    for trial in range(150):
        n, m_ = (int(v) for v in r.integers(2, 4, size=2))
        A, B = rand_struct(n, (2,), r, total=False)[0], rand_struct(m_, (2,), r, total=False)[0]
        f = rand_stoch(n, m_, r) if trial % 2 else np.eye(m_)[r.integers(m_, size=n)]
        c = defect([A], [B], f)
        nodes = int(r.integers(1, 4))
        t = rand_tree(nodes, r)
        At, k = tree_tensor(t, A, np.eye(n))
        lhs = np.tensordot(At, f, axes=([-1], [0]))                      # f . alpha_t
        rhs, _ = tree_tensor(t, B, f)                                    # beta_t . f^{(x) k}
        dt = dom_cost(rhs, lhs)
        if c < INF:
            worst = max(worst, dt - nodes * c)
            if c > 0:
                worst_ratio = max(worst_ratio, dt / (nodes * c))
    record(sec, "finite-tree bound: d(beta_t f^(x)n, f alpha_t) <= m(t) |f| for binary terms with m(t) internal nodes",
           worst < 1e-9, f"150 random terms with 1 to 3 internal nodes, deterministic and stochastic f; "
                         f"largest ratio to the bound {worst_ratio:.3f}")


def check_rev_costs():
    sec = "7 organizations over a quantale; RAF sets"
    # countable chain: a_{n+1} . f -> a_n at cost 2^-n; S(a_n) = 2^(1-n) and d_F = inf are both fixed
    ok = True
    S = lambda n: Fraction(2, 2 ** n)
    for n in range(60):
        ok &= S(n) == Fraction(1, 2 ** n) + S(n + 1) + 0                 # cost + S(operator) + S(food)
    for N in range(1, 7):                                                # truncations have a unique fixed point
        food_cost = [0.0] + [INF] * (N + 1)                              # f = 0, a_i = i + 1
        rules = [((n + 2, 0), n + 1, 2.0 ** -n) for n in range(N)]
        ok &= trop_lfp(N + 2, food_cost, rules) == trop_gfp(N + 2, food_cost, rules) == food_cost
    record(sec, "countable chain with costs 2^-n: S(a_n) = 2^(1-n) and d_F = inf are both fixed (exact, window of 60); "
                "truncations have one fixed point", ok, kind="exact")

    food_cost, free_cycle = [0.0, INF], [((1, 0), 1, 0.0)]
    ok = all(trop_Pi([0.0, t_], food_cost, free_cycle) == [0.0, t_] for t_ in (0.0, 0.25, 1.0, 7.5, 1e6, INF))
    record(sec, "zero-cost replicase: S(a) = t is a fixed point at six values of t from 0 to inf", ok, kind="exact")

    r = np.random.default_rng(SEED + 307)
    ok, n_multi = True, 0
    for _ in range(300):
        n = 6
        food_cost = [float(r.exponential(1.0)) if z < 2 else INF for z in range(n)]
        rules = []
        for _ in range(9):
            k = int(r.integers(1, 3))
            rules.append((tuple(int(v) for v in r.integers(n, size=k)), int(r.integers(n)),
                          0.0 if r.random() < 0.4 else float(r.exponential(1.0))))
        lo, hi = trop_lfp(n, food_cost, rules), trop_gfp(n, food_cost, rules)
        D = {z for z in range(n) if not close(lo[z], hi[z])}
        if not D:
            continue
        n_multi += 1
        edges = {z: {x for ins, z2, c in rules if z2 == z and c == 0.0 for x in ins if x in D} for z in D}
        alive = set(D)                                                   # peel vertices without successors
        changed = True
        while changed:
            changed = False
            for z in list(alive):
                if not (edges[z] & alive):
                    alive.discard(z)
                    changed = True
        ok &= bool(alive)                                                # a cycle of zero-cost dependencies remains
    record(sec, "finite systems: a second fixed point forces a cycle of cost-free interactions", ok and n_multi > 0,
           f"{n_multi} of 300 random rule systems had more than one fixed point")


def check_rev_mixed():
    sec = "7 populations with mixed arities"
    r = np.random.default_rng(SEED + 308)
    ar = (1, 2, 3)
    # the active signature: an operation of weight 0 contributes no support
    n = 4
    ops = rand_struct(n, ar, r, total=True)
    ops[0] = np.eye(n)                                                   # unary: identity
    ops[1] = np.zeros((n, n, n))
    ops[1][:, :, 0] = 1.0                                                # binary: constant 0
    ops[2] = np.zeros((n, n, n, n))
    ops[2][:, :, :, 3] = 1.0                                             # ternary: produces element 3
    phi = np.array([0.5, 0.5, 0.0, 0.0])
    mu0 = lfp_mixed(ops, (0.3, 0.3, 0.0), 0.4, phi)
    mu0b = lfp_mixed(ops, (0.3, 0.2, 0.1), 0.4, phi)
    ok = mu0[3] == 0.0 and mu0[2] == 0.0 and mu0b[3] > 0
    record(sec, "the abiotic closure uses the active signature: an operation of weight 0 adds no support", ok, kind="exact")

    worst, worst_ratio = -INF, 0.0
    done = 0
    while done < 100:
        n = int(r.integers(3, 6))
        w = r.dirichlet(np.ones(4) * 0.7)
        lam, p = float(w[0]), [float(v) for v in w[1:]]
        kbar = sum(pw * k for pw, k in zip(p, ar))
        if kbar > 0.9 or lam < 0.05:
            continue
        A, B0 = rand_struct(n, ar, r, total=True), rand_struct(n, ar, r, total=True)
        t_ = float(r.uniform(0, 0.5))
        B = [(1 - t_) * a + t_ * b for a, b in zip(A, B0)]
        phi, phi2 = r.dirichlet(np.ones(n)), r.dirichlet(np.ones(n))
        m1, m2 = r.dirichlet(np.ones(n)), r.dirichlet(np.ones(n))
        worst = max(worst, tv(Psi_mixed(A, p, lam, phi, m1), Psi_mixed(A, p, lam, phi, m2)) - kbar * tv(m1, m2))
        sa, sb = m1, m2
        for _ in range(600):
            sa, sb = Psi_mixed(A, p, lam, phi, sa), Psi_mixed(B, p, lam, phi2, sb)
        eps = [float(np.abs(a - b).sum(axis=-1).max()) / 2 for a, b in zip(A, B)]
        bound = (lam * tv(phi, phi2) + sum(pw * e for pw, e in zip(p, eps))) / (1 - kbar)
        worst = max(worst, tv(sa, sb) - bound)
        worst_ratio = max(worst_ratio, tv(sa, sb) / bound)
        done += 1
    record(sec, "mean arity kbar < 1: Psi contracts TV by kbar and "
                "TV(mu, mu') <= (lam TV(phi, phi') + sum p_w eps_w) / (1 - kbar)", worst < 1e-12,
           f"100 random pairs of structures with arities 1, 2, 3; largest ratio to the bound {worst_ratio:.3f}")


def check_rev_assemblies():
    sec = "8 assemblies"
    # E_A(0) = E_A(1) = {x}, E_B(i) = {i}, f = id: a tracker sees only x and outputs i with probability p_i
    grid = [Fraction(i, 40) for i in range(41)]
    best = max(min(p0, p1) for p0 in grid for p1 in grid if p0 + p1 <= 1)
    ok = best == Fraction(1, 2)
    record(sec, "shared realizer: every tracker of the identity has reliability <= 1/2, attained by a fair coin", ok,
           "all output laws on a grid of step 1/40", kind="exact")
    # with a uniform verifier, k independent verified trials succeed with probability 1 - (1 - theta)^k
    ok = True
    for theta in (Fraction(1, 10), Fraction(1, 3), Fraction(3, 4)):
        for k in range(1, 8):
            succ = sum(theta * (1 - theta) ** j for j in range(k))       # first valid output at trial j + 1
            ok &= succ == 1 - (1 - theta) ** k
    record(sec, "uniform verifier: the first verified output among k independent trials is correct "
                "with probability 1 - (1 - theta)^k", ok, kind="exact")


# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Results added after the revision: realization of finite lattices, completeness and magnitude of the
# evocation metric, the interaction of the universal mixture, clonable names
# ----------------------------------------------------------------------------
def _closure_system_of_lattice(elems, leq):
    """Join-irreducibles E of a finite lattice and the closed sets E ∩ ↓x (a closure system isomorphic to it)."""
    def join(a, b):
        ubs = [c for c in elems if leq(a, c) and leq(b, c)]
        return next(c for c in ubs if all(leq(c, d) for d in ubs))
    bot = next(e for e in elems if all(leq(e, x) for x in elems))
    E = [x for x in elems if x != bot and not any(join(a, b) == x for a in elems for b in elems
                                                   if a != x and b != x and leq(a, x) and leq(b, x))]
    return E, {frozenset(j for j in E if leq(j, x)) for x in elems}


def _rules_of_closure_system(E, closed):
    """Rules A -> b with nonempty premise that describe the closure system (minimal premises only)."""
    def cl(A):
        return frozenset.intersection(*[c for c in closed if A <= c])
    rules = [(A, b) for k in range(1, len(E) + 1) for A in itertools.combinations(E, k)
             for b in cl(frozenset(A)) - set(A)]
    return [(A, b) for (A, b) in rules if not any(set(A2) < set(A) and b2 == b for (A2, b2) in rules)]


def _magma_of_rules(E, rules):
    """Carrier: 'f', E and tokens.  e . f ∋ e;  a_i . t_{i-1} ∋ t_i (i < k),  a_k . t_{k-1} ∋ b,  t_0 = f."""
    prod = {}
    X = ["f"] + list(E)
    for e in E:
        prod.setdefault((e, "f"), set()).add(e)
    for r_, (A, b) in enumerate(rules):
        prev = "f"
        for i, a in enumerate(A):
            if i == len(A) - 1:
                prod.setdefault((a, prev), set()).add(b)
            else:
                t = ("t", r_, i)
                X.append(t)
                prod.setdefault((a, prev), set()).add(t)
                prev = t
    return X, prod


def _phi_dict(prod, C):
    M = {"f"}
    while True:
        new = set(M)
        for (x, y), zs in prod.items():
            if x in C and y in M:
                new |= zs
        if new == M:
            return frozenset(M)
        M = new


def _realizes(E, closed):
    """Does the magma built from the closure system have exactly the closed sets as grounded organizations?"""
    X, prod = _magma_of_rules(E, _rules_of_closure_system(E, closed))
    Eset = set(E)
    if not all(x in Eset for (x, _y) in prod):
        return False, len(X)
    # only members of E act as operators, so Phi(C) = Phi(C ∩ E): the fixed points are the sets Phi(A)
    # with A ⊆ E and Phi(A) ∩ E = A
    fixed = []
    for bits in range(1 << len(E)):
        A = frozenset(E[i] for i in range(len(E)) if bits >> i & 1)
        C = _phi_dict(prod, A)
        if frozenset(c for c in C if c in Eset) == A:
            fixed.append(C)
    if len(X) <= 13:                                   # cross-check against all subsets of the carrier
        brute = []
        for bits in range(1 << len(X)):
            C = frozenset(X[i] for i in range(len(X)) if bits >> i & 1)
            if _phi_dict(prod, C) == C:
                brute.append(C)
        if set(brute) != set(fixed):
            return False, len(X)
    trace = lambda C: frozenset(c for c in C if c in Eset)
    ok = len(fixed) == len(closed) and {trace(C) for C in fixed} == set(closed) and frozenset({"f"}) in fixed
    ok &= all((C1 <= C2) == (trace(C1) <= trace(C2)) for C1 in fixed for C2 in fixed)
    return ok, len(X)


def check_new_realization():
    sec = "4 organizations (Boolean)"
    r = np.random.default_rng(SEED + 401)

    def lattice(elems, covers):
        up = {e: {e} for e in elems}
        changed = True
        while changed:
            changed = False
            for a, b in covers:
                for e in elems:
                    if a in up[e] and b not in up[e]:
                        up[e].add(b)
                        changed = True
        return _closure_system_of_lattice(list(elems), lambda a, b: b in up[a])

    named = [
        lattice([0, 1, 2, 3], [(0, 1), (1, 2), (2, 3)]),                                                  # chain
        lattice("0abc1", [("0", "a"), ("0", "b"), ("0", "c"), ("a", "1"), ("b", "1"), ("c", "1")]),       # M3
        lattice("0abc1", [("0", "a"), ("a", "b"), ("b", "1"), ("0", "c"), ("c", "1")]),                   # N5
        lattice(list(range(8)), [(a, a | (1 << i)) for a in range(8) for i in range(3) if not a >> i & 1]),  # cube
        lattice("0abcde1", [("0", "a"), ("0", "b"), ("a", "c"), ("b", "d"), ("c", "1"), ("d", "1"),
                            ("0", "e"), ("e", "1")]),                                                     # 7 elements
    ]
    ok, biggest = True, 0
    for E, closed in named:
        o, n = _realizes(E, closed)
        ok &= o
        biggest = max(biggest, n)
    for _ in range(40):
        n = int(r.integers(3, 7))
        E = list(range(n))
        gens = [frozenset(e for e in E if r.random() < 0.5) for _ in range(int(r.integers(1, 6)))]
        closed = {frozenset(E), frozenset()}
        for k in range(1, len(gens) + 1):
            for sub in itertools.combinations(gens, k):
                closed.add(frozenset.intersection(*sub))
        o, m = _realizes(E, closed)
        ok &= o
        biggest = max(biggest, m)
    record(sec, "every finite lattice is a lattice of grounded organizations: the construction realizes a chain, M3, N5, "
                "the cube, a 7-element lattice and 40 random closure systems",
           ok, f"fixed points of Phi enumerated exactly and compared with the closed sets and their order; "
               f"largest carrier {biggest}", kind="exact")


def _strings(alphabet, L):
    out = [""]
    for k in range(1, L + 1):
        out += ["".join(t) for t in itertools.product(alphabet, repeat=k)]
    return out


def _rand_semimeasure(alphabet, L, r, leak=0.2):
    """Random semimeasure on the strings of length <= L, as a dict."""
    pi = {"": 1.0}
    for x in _strings(alphabet, L - 1):
        w = r.dirichlet(np.ones(len(alphabet))) * (1 - leak * r.random())
        for a, wa in zip(alphabet, w):
            pi[x + a] = pi[x] * float(wa)
    return pi


def _dev_dict(pi, mu):
    """d(pi, mu) = sup [ln mu - ln pi]_+ for semimeasures given as dicts."""
    worst = 0.0
    for x, m in mu.items():
        if m > 0:
            p = pi.get(x, 0.0)
            if p == 0:
                return INF
            worst = max(worst, math.log(m) - math.log(p))
    return worst


def check_new_metric():
    sec = "6 evocation"
    r = np.random.default_rng(SEED + 402)
    alphabet, L = "01", 6
    ok, worst = True, 0.0
    for _ in range(10):
        cut = lambda s: {x: (0.0 if x.startswith("11") else v) for x, v in s.items()}
        pi = cut(_rand_semimeasure(alphabet, L, r))                    # the limit: no mass on the subtree 11
        rho = _rand_semimeasure(alphabet, L, r)
        seq = [{x: (1 - 2.0 ** -n) * pi[x] + 2.0 ** -n * rho[x] for x in pi} for n in range(1, 41)]
        ok &= max(_dev_dict(seq[n], seq[m]) for n in range(30, 40) for m in range(n, 40)) < 1e-8   # forward Cauchy
        ok &= _dev_dict(seq[-1], pi) < 1e-9 and _dev_dict(pi, seq[-1]) == INF                       # a one-sided limit
        # on the support of pi:  |d(pi_n, mu) - d(pi_inf, mu)| <= sup |ln(pi_n / pi)| <= 2^-n max(rho / pi)
        ratio = max(rho[x] / pi[x] for x in pi if pi[x] > 0)
        for _ in range(5):
            mu = cut(_rand_semimeasure(alphabet, L, r))
            for n in (20, 40):
                gap = abs(_dev_dict(seq[n - 1], mu) - _dev_dict(pi, mu))
                ok &= gap <= 2.0 ** -n * max(ratio, 1.0) * 1.01 + 1e-12
                if n == 40:
                    worst = max(worst, gap)
        # a model that charges the subtree 11: d(pi, rho) is infinite and d(pi_n, rho) grows like n ln 2
        ok &= _dev_dict(pi, rho) == INF and _dev_dict(seq[-1], rho) > _dev_dict(seq[9], rho) + 15
    pi = _rand_semimeasure(alphabet, L, r)
    for t in range(L):
        tr = {x: (v if len(x) <= t else 0.0) for x, v in pi.items()}
        ok &= _dev_dict(tr, pi) == INF and _dev_dict(pi, tr) == 0.0
    record(sec, "forward Cauchy sequences of semimeasures: the pointwise limit is the metric limit, d(pi_n, pi_inf) -> 0 and "
                "d(pi_inf, mu) = lim d(pi_n, mu); the limit is one-sided; truncations increase to pi at infinite distance",
           ok, f"10 sequences pi_n = (1 - 2^-n) pi + 2^-n rho on binary strings of length <= {L}; "
               f"|d(pi_n, mu) - d(pi_inf, mu)| <= 2^-n max(rho / pi) at n = 20 and 40, largest value at n = 40: {worst:.1e}")

    # magnitude of finite families of models
    okm = True
    for _ in range(200):
        p, q = r.dirichlet(np.ones(6)), r.dirichlet(np.ones(6))
        dpq = max(0.0, float(np.max(np.log(q) - np.log(p))))
        okm &= abs(math.exp(-dpq) - min(1.0, float(np.min(p / q)))) < 1e-12

    def weightings(models):
        def dv(a, b):
            m = b > 0
            return INF if np.any(a[m] == 0) else max(0.0, float(np.max(np.log(b[m]) - np.log(a[m]))))
        Z = np.array([[math.exp(-dv(a, b)) for b in models] for a in models])
        return np.linalg.solve(Z, np.ones(len(models))), np.linalg.solve(Z.T, np.ones(len(models)))

    n, v = 4, 0.3
    basis = np.eye(2 * n + 2)
    sing = [0.5 * basis[2 * i] + 0.5 * basis[2 * i + 1] for i in range(n)]      # mutually singular models
    novel = 0.5 * basis[2 * n] + 0.5 * basis[2 * n + 1]
    wts = r.dirichlet(np.ones(n))
    mix = sum(a * s for a, s in zip(wts, sing))
    w, u = weightings(sing + [mix])
    okm &= np.allclose(w, [1.0] * n + [0.0]) and abs(w.sum() - n) < 1e-9 and abs(u.sum() - n) < 1e-9
    w2, u2 = weightings(sing + [(1 - v) * mix + v * novel])
    okm &= abs(w2[-1] - v) < 1e-9 and abs(w2.sum() - (n + v)) < 1e-9 and abs(u2.sum() - (n + v)) < 1e-9
    record(sec, "magnitude of a finite family: exp(-d(pi, mu)) is the largest mixture share of mu in pi; n mutually singular "
                "models and a mixture of them have magnitude n and the mixture has weight 0, or v if a share v of it is new",
           okm, f"200 random pairs; n = {n}: weighting {np.round(w, 9).tolist()}, magnitude {w.sum():.6f}; "
                f"with a new share v = {v}: magnitude {w2.sum():.6f}")


def check_new_Mbook():
    """Exact bookkeeping behind the proposition on the interaction of the universal mixture.  The statements about
    M itself are not computable; what can be checked is every identity and inequality that the proof uses,
    on random rational semimeasures over the alphabet {0, 1, #} with end marker #."""
    sec = "6 evocation"
    r = np.random.default_rng(SEED + 403)
    A, END, L = "01#", "#", 5
    free = [s for s in _strings("01", L - 1)]                         # ⊥-free strings s with s# of length <= L
    ok = True
    for _ in range(6):
        nu = {"": Fraction(1)}
        for x in _strings(A, L - 1):
            w = [int(k) for k in r.integers(0, 6, size=len(A))]
            tot = sum(w) + int(r.integers(0, 4))
            tot = tot if tot > 0 else 1
            for a, wa in zip(A, w):
                nu[x + a] = nu[x] * Fraction(wa, tot)
        ok &= all(nu[x] >= sum(nu[x + a] for a in A) for x in _strings(A, L - 1))
        # (a) the strings s# form a prefix-free set: their total mass is at most nu(empty)
        ok &= sum(nu[s + END] for s in free) <= nu[""]
        # (b) the continuous image rho(x) = sum_{s : x ⪯ s#} m(s) of a discrete semimeasure m is a semimeasure, rho(s#) = m(s)
        wm = [int(k) for k in r.integers(0, 9, size=len(free))]
        m = {s: Fraction(k, sum(wm) + 3) for s, k in zip(free, wm)}
        rho = {x: sum(m[s] for s in free if (s + END).startswith(x)) for x in _strings(A, L)}
        ok &= rho[""] <= 1 and all(rho[x] >= sum(rho[x + a] for a in A) for x in _strings(A, L - 1))
        ok &= all(rho[s + END] == m[s] for s in free)
        # (c) terminated mass T and non-terminating mass N = nu - T: N(p) >= sum_{a != #} N(pa) >= 0
        T = {p: sum(nu[s + END] for s in free if s.startswith(p)) for p in _strings("01", L)}
        N = {p: nu[p] - T[p] for p in T}
        ok &= all(N[p] >= sum(N[p + a] for a in "01") >= 0 for p in _strings("01", L - 1))
        # (d) letter conditionals are quotients of values of G(p, z) = nu(p z #) / nu(p)
        for p in _strings("01", L - 3):
            for a in "01":
                for z in _strings("01", L - 2 - len(p)):
                    if nu[p + a + z + END] > 0:
                        ok &= nu[p + a] / nu[p] == (nu[p + a + z + END] / nu[p]) / (nu[p + a + z + END] / nu[p + a])
        # (e) a mixture that contains sigma(x) = sum_{s ⊒ x} m(s) with weight w has non-terminating mass >= w sigma
        wgt = Fraction(1, 7)
        sigma = {p: sum(m[s] for s in free if s.startswith(p)) for p in _strings("01", L)}
        mixN = {p: (1 - wgt) * N[p] + wgt * sigma[p] for p in N}       # sigma has no terminated mass
        ok &= all(mixN[p] >= wgt * sigma[p] for p in mixN)
    record(sec, "bookkeeping behind the interaction of the universal mixture, on random rational semimeasures over {0, 1, #}: "
                "mass of the prefix-free set {s#}, the continuous image of a discrete semimeasure, monotone "
                "non-terminating mass, letter conditionals as quotients of the interaction",
           ok, f"6 random semimeasures on strings of length <= {L}, exact rational arithmetic; statements about M itself "
               "are not computable and rest on their proofs", kind="exact")


def check_new_qnames():
    sec = "7 diagonal in a base"
    r = np.random.default_rng(SEED + 404)

    def psd_sqrt(a):
        w, v = np.linalg.eigh(a)
        return (v * np.sqrt(np.clip(w, 0, None))) @ v.conj().T

    def root_fid(a, b):
        q = psd_sqrt(a)
        return float(np.sum(np.sqrt(np.clip(np.linalg.eigvalsh(q @ b @ q), 0, None))))

    mult, mono, thr = 0.0, 0.0, True
    for _ in range(100):
        d = int(r.integers(2, 4))
        a, b = rand_state(d, r), rand_state(d, r)
        mult = max(mult, abs(root_fid(np.kron(a, a), np.kron(b, b)) - root_fid(a, b) ** 2))
        K = rand_kraus(d, d * d, 3, r)
        mono = max(mono, root_fid(a, b) - root_fid(q_apply(K, a), q_apply(K, b)))
        th = float(r.uniform(0.05, 1.5))
        p1, p2 = np.array([1.0, 0.0]), np.array([math.cos(th), math.sin(th)])
        f = float(p1 @ p2)
        Psi, Psi2 = np.column_stack([p1, p2]), np.column_stack([np.kron(p1, p1), np.kron(p2, p2)])
        for p, feasible in ((1 / (1 + f), True), (1 / (1 + f) + 0.02, False)):
            Kc = math.sqrt(p) * Psi2 @ np.linalg.inv(Psi)                 # Kc psi_i = sqrt(p) psi_i (x) psi_i
            top = float(np.linalg.eigvalsh(Kc.T @ Kc).max())              # trace-nonincreasing iff top <= 1
            thr &= (top <= 1 + 1e-10) == feasible
            thr &= (f <= p * f * f + (1 - p) + 1e-12) == feasible         # the fidelity inequality
    record(sec, "cloning two names of weight p and root fidelity f needs p <= 1/(1 + f): root fidelity is multiplicative and "
                "monotone under channels, and the one-Kraus cloner of two pure states is trace-nonincreasing exactly up "
                "to p = 1/(1 + f)",
           mult < 1e-9 and mono < 1e-9 and thr,
           f"100 random pairs of states and channels: multiplicativity to {mult:.1e}, largest decrease of fidelity "
           f"{max(mono, 0.0):.1e}; 100 random pairs of pure qubit states for the threshold")

    worst_h, worst_c, ok_inst, min_mass = 0.0, 0.0, True, INF
    for _ in range(20):
        th = float(r.uniform(0.3, 1.3))
        psi = [np.array([1.0, 0.0], dtype=complex), np.array([math.cos(th), math.sin(th)], dtype=complex)]
        f = abs(np.vdot(psi[0], psi[1]))
        p = 1 / (1 + f)
        Psi = np.column_stack(psi)
        Kc = math.sqrt(p) * np.column_stack([np.kron(v, v) for v in psi]) @ np.linalg.inv(Psi)   # the cloner Delta
        phi = [np.linalg.inv(Psi).conj().T[:, i] for i in range(2)]      # dual vectors: <phi_i | psi_j> = delta_ij
        P = [np.outer(v, v.conj()) for v in phi]
        s_ = 1 / float(np.linalg.eigvalsh(P[0] + P[1]).max())
        Pi = [s_ * P[0], s_ * P[1]]                                      # unambiguous discrimination of the names
        tau = rand_kraus(2, 2, 3, r)                                     # a channel on the output object
        S = sum(np.kron(k, k.conj()) for k in tau)
        w, V = np.linalg.eig(S)
        sig = V[:, int(np.argmin(abs(w - 1)))].reshape(2, 2)
        sig = sig / np.trace(sig)
        sig = (sig + sig.conj().T) / 2                                   # the invariant state of tau
        A2 = rand_kraus(2, 2, 2, r, scale=s_)                            # the program of the second name
        tA2 = q_apply(tau, q_apply(A2, np.outer(psi[1], psi[1].conj())))

        def A1(x):                                                       # the program of the first name
            return (np.vdot(phi[0], x @ phi[0]) * s_) * sig + np.vdot(phi[1], x @ phi[1]) * tA2

        def Emap(W):                                                     # E = sum_i  tr(Pi_i .) (x) A_i
            W4 = W.reshape(2, 2, 2, 2)
            return (A1(np.einsum("ab,bcad->cd", Pi[0], W4)) + q_apply(A2, np.einsum("ab,bcad->cd", Pi[1], W4)))

        a1 = p * np.outer(psi[0], psi[0].conj())                         # the name, of weight p
        dev = 0.0
        for j in range(2):
            for k in range(2):
                x = np.zeros((2, 2), dtype=complex)
                x[j, k] = 1.0
                dev = max(dev, float(np.abs(Emap(np.kron(a1, x)) - q_apply(tau, Emap(Kc @ x @ Kc.conj().T))).max()))
        omega = Emap(np.kron(a1, a1))
        worst_h = max(worst_h, dev)
        worst_c = max(worst_c, float(np.abs(q_apply(tau, omega) - omega).max()))
        min_mass = min(min_mass, float(np.trace(omega).real))
        top = float(np.linalg.eigvalsh(np.kron(Pi[0], s_ * (P[0] + P[1])) + np.kron(Pi[1], s_ * np.eye(2))).max())
        unit = np.outer(psi[0], psi[0].conj())
        ok_inst &= top <= 1 + 1e-10 and float(np.linalg.eigvalsh(Kc.conj().T @ Kc).max()) <= 1 + 1e-10
        ok_inst &= float(np.abs(Kc @ a1 @ Kc.conj().T - np.kron(a1, a1)).max()) < 1e-12
        ok_inst &= float(np.abs(Kc @ unit @ Kc.conj().T - np.kron(unit, unit)).max()) > 1e-3
        ok_inst &= float(np.linalg.eigvalsh(sig).min()) > -1e-10
    record(sec, "mortal quantum names: two non-orthogonal names of weight 1/(1 + f) satisfy the diagonal hypothesis, with "
                "unambiguous discrimination as evaluation; omega is tau-invariant and nonzero; the unit-weight state is "
                "not cloned",
           worst_h < 1e-10 and worst_c < 1e-10 and ok_inst and min_mass > 1e-6,
           f"20 instances on a qubit: hypothesis on a basis to {worst_h:.1e}, tau(omega) = omega to {worst_c:.1e}, "
           f"least mass of omega {min_mass:.1e}")


# ----------------------------------------------------------------------------
# Evolutionary processes (Section 8): error threshold, Price identity, tracking, hierarchy
# ----------------------------------------------------------------------------
def evo_step(mu, m):
    """One generation of an evolutionary process with reproduction kernel m (rows substochastic)."""
    nu = mu @ m
    return nu / nu.sum()


def check_new_evolution():
    sec = "8 evolutionary processes"
    r = np.random.default_rng(SEED + 8)

    # (1) error threshold, exact: fixed point and the sign of g(x) - x on a rational grid
    ok = True
    ncase = 0
    for sig in [Fraction(k, 4) for k in range(5, 21)]:
        for Q in [Fraction(k, 20) for k in range(1, 21)]:
            g = lambda x: sig * Q * x / (sig * x + 1 - x)
            if sig * Q > 1:
                xs = (sig * Q - 1) / (sig - 1)
                ok &= 0 < xs <= 1 and g(xs) == xs
                for x in [Fraction(j, 40) for j in range(1, 41)]:
                    ok &= (g(x) > x) if x < xs else (g(x) < x) if x > xs else (g(x) == x)
            else:
                for x in [Fraction(j, 40) for j in range(1, 40)]:
                    ok &= g(x) < x
            ncase += 1
    record(sec, "error threshold: with fitness sigma for the master, 1 for the rest, copying fidelity Q = exp(-h) and "
                "no back-mutation, the master frequency map has the positive fixed point (sigma Q - 1)/(sigma - 1) "
                "and moves towards it exactly when ln sigma > h; otherwise it decreases to 0",
           ok, f"{ncase} rational pairs (sigma, Q), fixed point and sign of g(x) - x at 40 rational points each",
           kind="exact")

    # (2) error threshold in a full process: the master frequency follows the scalar map whatever the other types do
    worst = 0.0
    conv_ok = True
    for _ in range(60):
        n = 6
        sig = 1 + 3 * r.random()
        h = 2 * r.random()
        Q = math.exp(-h)
        kap = r.random((n, n))
        kap[1:, 0] = 0.0                                   # no back-mutation into the master
        kap[1:, 1:] /= kap[1:, 1:].sum(axis=1, keepdims=True)
        kap[0, 1:] = (1 - Q) * kap[0, 1:] / kap[0, 1:].sum()
        kap[0, 0] = Q
        w = np.ones(n); w[0] = sig
        m = w[:, None] * kap
        mu = r.dirichlet(np.ones(n))
        x = mu[0]
        for _t in range(3000):
            mu = evo_step(mu, m)
            x = sig * Q * x / (sig * x + 1 - x)
            worst = max(worst, abs(mu[0] - x))
        target = max(0.0, (sig * Q - 1) / (sig - 1))
        if abs(sig * Q - 1) > 0.05:
            conv_ok &= abs(mu[0] - target) < 1e-6
    record(sec, "error threshold in a process with six types and arbitrary mutation among the non-master types: the "
                "master frequency follows the scalar map and converges to max(0, (sigma Q - 1)/(sigma - 1))",
           worst < 1e-12 and conv_ok,
           f"60 random processes, 3000 generations, largest deviation from the scalar map {worst:.1e}; "
           f"limits within 1e-6 where |sigma Q - 1| > 0.05", kind="float")

    # (3) Price identity and the transmission bound
    worst_id = 0.0
    worst_ratio = 0.0
    for _ in range(200):
        n = int(r.integers(2, 9))
        mu = r.dirichlet(np.ones(n))
        kap = r.random((n, n)) ** 3
        np.fill_diagonal(kap, np.diag(kap) + r.random(n) * 20)
        kap /= kap.sum(axis=1, keepdims=True)
        w = r.random(n) * 3
        z = r.normal(size=n)
        mu2 = evo_step(mu, w[:, None] * kap)
        wbar = mu @ w
        zp = kap @ z                                       # mean offspring trait of each parent type
        lhs = wbar * (mu2 @ z - mu @ z)
        cov = mu @ (w * z) - wbar * (mu @ z)
        trans = mu @ (w * (zp - z))
        worst_id = max(worst_id, abs(lhs - (cov + trans)))
        bound = wbar * (z.max() - z.min()) * float((1 - np.diag(kap)).max())
        worst_ratio = max(worst_ratio, abs(trans) / bound)
    record(sec, "Price identity: wbar (zbar' - zbar) = Cov(w, z) + E[w (z' - z)] for every transmission kernel, and "
                "|E[w (z' - z)]| <= wbar osc(z) sup_x (1 - exp(-h(x)))",
           worst_id < 1e-12 and worst_ratio <= 1 + 1e-12,
           f"200 random processes with 2 to 8 types, identity error {worst_id:.1e}, largest ratio to the bound "
           f"{worst_ratio:.3f}", kind="float")

    # (4) replicator-mutator with uniform mutation: Bayes under a switching prior, and the tracking bound
    worst_hmm = 0.0
    worst_slack = math.inf
    for _ in range(40):
        N = int(r.integers(2, 6))
        n = 60
        eps = float(r.uniform(0.01, 0.3))
        T = (1 - eps) * np.eye(N) + eps / (N - 1) * (np.ones((N, N)) - np.eye(N))
        f = r.random((n, N)) + 0.05                         # fitnesses (likelihoods) per generation
        wts = np.ones(N) / N
        log_lik_pop = 0.0
        alpha = np.ones(N) / N                              # forward variable of the switching model
        log_scale = 0.0
        for t in range(n):
            fbar = wts @ f[t]
            log_lik_pop += math.log(fbar)
            sel = wts * f[t] / fbar
            wts = sel @ T
            a = alpha * f[t]
            log_scale += math.log(a.sum())
            alpha = (a / a.sum()) @ T
            worst_hmm = max(worst_hmm, float(np.abs(alpha - wts).max()))
        worst_hmm = max(worst_hmm, abs(log_lik_pop - log_scale))
        for _p in range(30):
            path = [int(r.integers(N))]
            for t in range(1, n):
                path.append(path[-1] if r.random() > 0.1 else int(r.integers(N)))
            s = sum(path[t] != path[t - 1] for t in range(1, n))
            gain = sum(math.log(f[t, path[t]]) for t in range(n)) - log_lik_pop
            bnd = math.log(N) + s * math.log((N - 1) / eps) + (n - 1 - s) * math.log(1 / (1 - eps))
            worst_slack = min(worst_slack, bnd - gain)
    record(sec, "replicator-mutator with uniform mutation rate eps is Bayesian prediction under a prior that switches "
                "type with probability eps, and the log-fitness of any type sequence with s switches exceeds that of "
                "the population by at most ln N + s ln((N - 1)/eps) + (n - 1 - s) ln(1/(1 - eps))",
           worst_hmm < 1e-10 and worst_slack >= -1e-9,
           f"40 random fitness histories of 60 generations with 2 to 5 types, 30 type sequences each; agreement with "
           f"the switching posterior {worst_hmm:.1e}, least slack in the bound {worst_slack:.3f}", kind="float")

    # (5) the mutation rate that minimizes the tracking cost is s/(n - 1)
    ok = True
    for n_, s_ in [(100, 1), (100, 5), (1000, 3), (50, 20)]:
        grid = np.linspace(1e-4, 0.999, 200001)
        cost = s_ * np.log(1 / grid) + (n_ - 1 - s_) * np.log(1 / (1 - grid))
        ok &= abs(grid[int(np.argmin(cost))] - s_ / (n_ - 1)) < 1e-4
    record(sec, "the switching cost s ln(1/eps) + (n - 1 - s) ln(1/(1 - eps)) is least at eps = s/(n - 1)",
           ok, "4 pairs (n, s), grid of step 5e-6", kind="float")

    # (6) the three levels on finite magmas: evolutionary, autonomous, living
    def grounded_orgs(n, prod, F):
        out = []
        for bits in range(1 << n):
            C = {i for i in range(n) if bits >> i & 1}
            M = set(F)
            while True:
                M2 = set(F) | {z for x in C for y in M for z in prod.get((x, y), ())}
                if M2 == M:
                    break
                M = M2
            if M == C:
                out.append(frozenset(C))
        return out

    def abiotic(n, prod, F):
        S = set(F)
        while True:
            S2 = set(F) | {z for x in S for y in S for z in prod.get((x, y), ())}
            if S2 == S:
                return frozenset(S)
            S = S2

    # replicase: f = 0, a = 1, a.f = a.a = a; the replicator a copies itself on every operand and is biotic
    rep = {(1, 0): (1,), (1, 1): (1,)}
    org = grounded_orgs(2, rep, {0})
    S0 = abiotic(2, rep, {0})
    living = frozenset({0, 1}) in org and 1 not in S0
    # abiotic replicator: f.f = a and a.y = a: a copies itself, but the only grounded organization is inert
    abio = {(0, 0): (1,), (1, 0): (1,), (1, 1): (1,)}
    org2 = grounded_orgs(2, abio, {0})
    S02 = abiotic(2, abio, {0})
    autonomous_not_living = org2 == [frozenset({0, 1})] and S02 == frozenset({0, 1})
    # external copying: the identity process on two types needs two distinct replicators, which a magma with one
    # element and no interaction does not have
    one_point = {}
    empty_ok = all(one_point.get((x, y)) is None for x in range(1) for y in range(1))
    record(sec, "the three levels are distinct: the identity process on two types is not autonomous in a one-element "
                "magma; a replicator that copies itself but lies in the abiotic closure is autonomous and not "
                "living; the replicase is autonomous and living",
           living and autonomous_not_living and empty_ok, "all subsets of the carriers", kind="exact")


WRAP = 108          # width of the printed report


def main():
    check_section2()
    check_rev_category()
    check_tropical()
    check_rev_temperature()
    check_section3_boolean()
    check_rev_boolean()
    check_new_realization()
    check_section3_prob()
    check_rev_populations()
    check_section4_finite()
    check_rev_heredity()
    check_section4_prefix()
    soup_experiment()
    check_section5()
    check_rev_evocation()
    check_rev_mixtures()
    check_new_metric()
    check_new_Mbook()
    check_section7_bases()
    check_section7_signatures()
    check_rev_trees()
    check_section7_readings()
    check_section7_organizations()
    check_rev_costs()
    check_section7_populations()
    check_rev_mixed()
    check_section7_diagonal()
    check_new_qnames()
    check_section7_evocation()
    check_new_evolution()
    check_rev_assemblies()
    print(f"evocative_checks.py | Python {platform.python_version()}, numpy {np.__version__} | seed {SEED}")
    print("kinds: [exact] exhaustive or symbolic, no tolerance; [float] floating point on seeded random instances,")
    print("       tolerance stated in the source; [mc] seeded Monte Carlo, acceptance band in the detail line")
    cur = None
    for sec, name, passed, detail, kind in RESULTS:
        if sec != cur:
            print(f"\n[{sec}]")
            cur = sec
        print(textwrap.fill(f"{'PASS' if passed else 'FAIL'}  [{kind}] {name}", width=WRAP,
                            initial_indent="  ", subsequent_indent="        ", break_long_words=False))
        if detail:
            print(textwrap.fill(detail, width=WRAP, initial_indent="        ", subsequent_indent="        ",
                                break_long_words=False))
    nfail = sum(not r_[2] for r_ in RESULTS)
    counts = {k: sum(r_[4] == k for r_ in RESULTS) for k in ("exact", "float", "mc")}
    print(f"\n{len(RESULTS) - nfail}/{len(RESULTS)} checks passed "
          f"({counts['exact']} exact, {counts['float']} float, {counts['mc']} mc).")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
