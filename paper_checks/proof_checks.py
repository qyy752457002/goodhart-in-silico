"""Numerical cross-checks of the derivations in supplementary.tex (Sections 1.1-1.11).

Synthetic data only; no result files, no models. Usage:
    python proof_checks.py <repository dir>/code/sim
"""
import itertools
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import bounds  # noqa: E402  (the project's own confidence bounds)

rng = np.random.default_rng(0)
SIGMA = np.array([1.0, 0.75, 0.5, 0.25, 0.0])        # support map of five classes


def make_population(N, Q, n_questions=6, noise=0.25, bias=0.15):
    """Organisations with question sets, true supports and simulated expected supports."""
    orgs = []
    for _ in range(N):
        nq = rng.integers(1, n_questions + 1)
        props = rng.integers(0, Q, size=nq)                  # proposal of each question
        sig = SIGMA[rng.integers(0, 5, size=nq)]
        sig_hat = np.clip(0.5 * sig + 0.25 + bias + noise * rng.standard_normal(nq), 0, 1)
        orgs.append((props, sig, sig_hat))
    return orgs


def coefs(props, s, Q):
    """u(a) = c + d.a with phi = (1 - s) + x (2 s - 1), averaged over the questions."""
    n = len(props)
    c = (1 - s).sum() / n
    d = np.zeros(Q)
    np.add.at(d, props, (2 * s - 1) / n)
    return c, d


def utilities(orgs, Q):
    C, D, Ch, Dh = [], [], [], []
    for props, sig, sig_hat in orgs:
        c, d = coefs(props, sig, Q)
        ch, dh = coefs(props, sig_hat, Q)
        C.append(c); D.append(d); Ch.append(ch); Dh.append(dh)
    return np.array(C), np.array(D), np.array(Ch), np.array(Dh)


def S(x, y):
    """Within-group covariance with denominator N - 1, column-wise, summed later."""
    return ((x - x.mean(0)) * (y - y.mean(0))).sum(0) / (len(x) - 1)


# ------------------------------------------------------------------------------------------------
# 1. GUARD-lambda (Section 1.10): exact enumeration over all pilots and all packages
# ------------------------------------------------------------------------------------------------
N, Q, n = 10, 4, 4
orgs = make_population(N, Q)
C, D, Ch, Dh = utilities(orgs, Q)
assert np.allclose(C + 0.5 * D.sum(1), 0.5) and np.allclose(Ch + 0.5 * Dh.sum(1), 0.5), "constant is not 1/2"
packages = np.array(list(itertools.product([0, 1], repeat=Q)), dtype=float)
U = C[:, None] + D @ packages.T                       # (N, 2^Q) true utilities
Uh = Ch[:, None] + Dh @ packages.T                    # simulated
W = U.mean(0)
pilots = list(itertools.combinations(range(N), n))


def w_lambda(P, lam):
    P = list(P)
    T = [i for i in range(N) if i not in P]
    m = len(T)
    form1 = U[P].mean(0) + lam * (m / N) * (Uh[T].mean(0) - Uh[P].mean(0))
    rect = (U[P].sum(0) + Uh[T].sum(0) - m * (Uh[P] - U[P]).mean(0)) / N      # Eq. (3)
    form2 = (1 - lam) * U[P].mean(0) + lam * rect
    form3 = (U[P] - lam * Uh[P]).mean(0) + lam * Uh.mean(0)
    assert np.allclose(form1, form2) and np.allclose(form1, form3)
    return form1


V = lambda lam: (S(D - lam * Dh, D - lam * Dh)).sum()
lam_star = S(D, Dh).sum() / S(Dh, Dh).sum()
r = S(D, Dh).sum() / np.sqrt(S(D, D).sum() * S(Dh, Dh).sum())
worst = 0.0
for lam in [0.0, 0.3, 1.0, lam_star]:
    est = np.array([w_lambda(P, lam) for P in pilots])            # (pilots, packages)
    assert np.allclose(est.mean(0), W), "fixed-lambda estimate is biased"
    var_exact = est.var(0)                                        # exact over all C(N, n) pilots
    var_formula = (1 - n / N) * np.array([S(U[:, k] - lam * Uh[:, k], U[:, k] - lam * Uh[:, k])
                                          for k in range(len(packages))]) / n
    assert np.allclose(var_exact, var_formula)
    assert np.isclose(var_exact.mean(), (1 - n / N) / (4 * n) * V(lam)), "package average != V/4"
    worst = max(worst, abs(var_exact.mean() - (1 - n / N) / (4 * n) * V(lam)))
grid = np.linspace(-1, 3, 4001)
assert abs(grid[np.argmin([V(l) for l in grid])] - lam_star) < 1e-3
assert np.isclose(V(lam_star), (1 - r ** 2) * V(0))
assert (V(1) < V(0)) == ((S(Dh - D, Dh - D)).sum() < S(D, D).sum())
shift = rng.standard_normal(Q)                                    # constant per proposal
assert np.isclose(S(D, Dh + shift).sum() / S(Dh + shift, Dh + shift).sum(), lam_star)
# slope of the pooled regression with one intercept per proposal = the ratio of Section 1.10
Xc, Yc = Dh - Dh.mean(0), D - D.mean(0)
assert np.isclose((Xc * Yc).sum() / (Xc ** 2).sum(), lam_star)
# without the intercepts per proposal the slope differs (wording check)
X0, Y0 = Dh.ravel() - Dh.mean(), D.ravel() - D.mean()
slope_one_intercept = (X0 * Y0).sum() / (X0 ** 2).sum()
print(f"[1] GUARD-lambda: identities, unbiasedness, exact variance over {len(pilots)} pilots x "
      f"{len(packages)} packages, lambda* = {lam_star:.4f}, 1 - r^2 = {1 - r**2:.4f}: all hold "
      f"(largest gap {worst:.1e}); slope with one common intercept would be {slope_one_intercept:.4f}")

# estimated weight: biased (the text says so); cross-fitting is not exactly unbiased under SRSWOR
def lam_hat(P):
    P = list(P)
    if len(P) < 2:
        return 0.0
    den = S(Dh[P], Dh[P]).sum()
    return float(np.clip(S(D[P], Dh[P]).sum() / den, 0, 1)) if den > 1e-15 else 0.0


est_hat = np.array([w_lambda(P, lam_hat(P)) for P in pilots])
est_cf = []
for P in pilots:
    P = list(P)
    lams = np.array([lam_hat([j for j in P if j != i]) for i in P])
    est_cf.append((U[P] - lams[:, None] * (Uh[P] - Uh.mean(0))).mean(0))
est_cf = np.array(est_cf)
print(f"    bias over packages, estimated weight: max |bias| = {np.abs(est_hat.mean(0) - W).max():.2e}; "
      f"cross-fitted: {np.abs(est_cf.mean(0) - W).max():.2e} (non-zero: not exactly unbiased under SRSWOR)")

# ------------------------------------------------------------------------------------------------
# 2. Lemma 1 (Sandwich): random base sets, all packages
# ------------------------------------------------------------------------------------------------
viol = 0
for _ in range(2000):
    nq = rng.integers(1, 7)
    props = rng.integers(0, 3, size=nq)
    s = SIGMA[rng.integers(0, 5, size=nq)]
    b1, b2 = SIGMA[rng.integers(0, 5, size=nq)], SIGMA[rng.integers(0, 5, size=nq)]
    lo, hi = np.minimum(b1, b2), np.maximum(b1, b2)
    missed = (s < lo) | (s > hi)
    Si = (np.maximum(lo, 1 - hi) * missed).sum() / nq
    for a in itertools.product([0, 1], repeat=3):
        x = np.array(a)[props]
        u = (x * s + (1 - x) * (1 - s)).mean()
        ul = (x * lo + (1 - x) * (1 - hi)).mean()
        uh = (x * hi + (1 - x) * (1 - lo)).mean()
        viol += not (ul - Si - 1e-12 <= u <= uh + Si + 1e-12)
print(f"[2] Lemma 1: {viol} violations in 2,000 random organisations x 8 packages")

# ------------------------------------------------------------------------------------------------
# 3. Proposition 6 (GUARD-split): coverage of the construction, selection on the first part
# ------------------------------------------------------------------------------------------------
def split_cover(ucb, reps, N=30, n=16, Q=3, delta=0.1):
    orgs = make_population(N, Q, noise=0.35, bias=0.2)
    C, D, Ch, Dh = utilities(orgs, Q)
    pk = np.array(list(itertools.product([0, 1], repeat=Q)), dtype=float)
    U, Uh = C[:, None] + D @ pk.T, Ch[:, None] + Dh @ pk.T
    k = min(n - 1, max(1, int(np.floor(n / 2 + 0.5))))
    hits = 0
    for _ in range(reps):
        order = rng.permutation(N)[:n]
        A, R = order[:k], order[k:]
        T = np.setdiff1d(np.arange(N), order)
        rest = np.setdiff1d(np.arange(N), A)
        # select with A in the role of the pilot (Eq. 3), one group: max of rectified welfare
        rect = (U[A].sum(0) + Uh[rest].sum(0) - len(rest) * (Uh[A] - U[A]).mean(0)) / N
        j = int(np.argmax(rect))
        u, uh = U[:, j], Uh[:, j]
        cv = np.cov(u[A], uh[A])
        lam = float(np.clip(cv[0, 1] / cv[1, 1], 0, 1)) if cv[1, 1] > 1e-15 else 0.0
        pop = np.r_[R, T]
        z = u[pop] - lam * uh[pop]
        xx = (z + lam) / (1 + lam)
        nu = ucb(1 - xx[:len(R)], len(pop), delta)
        mu_lo = (1 + lam) * (1 - nu) - lam
        B = min(len(T), max(0.0, len(pop) * mu_lo - z[:len(R)].sum() + lam * uh[T].sum()))
        L = (u[order].sum() + B) / N
        hits += L <= u.mean() + 1e-12
    return hits / reps


hs = split_cover(bounds.hoeffding_serfling_ucb, 20000)
bet = split_cover(lambda x, N, d: bounds.betting_ucb_wor(x, N, d), 3000)
print(f"[3] Proposition 6: coverage at delta = 0.1, Hoeffding-Serfling {hs:.4f} (20,000 pilots), "
      f"betting {bet:.4f} (3,000 pilots); both must be >= 0.9")

# ------------------------------------------------------------------------------------------------
# 4. Remark after Theorem 2: Nash counterexample with values in [0, 1]
# ------------------------------------------------------------------------------------------------
geo = lambda v: float(np.prod(v) ** (1 / len(v)))
L_, U_ = np.array([0.0, 0.9]), np.array([0.1, 1.0])
print(f"[4] Nash: M0(U) - M0(L) = {geo(U_) - geo(L_):.3f} > max(U - L) = {np.max(U_ - L_):.1f} "
      f"with L = (0, 0.9), U = (0.1, 1)")
