"""Hierarchical bootstrap, paired permutation tests, effect sizes, Holm correction, binomial tests."""
import numpy as np
from scipy import stats


def summary(x):
    x = np.asarray(x, float)
    return {"mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if x.size > 1 else 0.0,
            "median": float(np.median(x)), "min": float(np.min(x)), "max": float(np.max(x)), "n": int(x.size)}


def hierarchical_bootstrap_ci(values, groups, n_boot=2000, alpha=0.05, seed=0, stat=np.mean):
    """Two-level bootstrap: resample groups (images) with replacement, then observations within each group."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, float); groups = np.asarray(groups)
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    bs = np.empty(n_boot)
    for b in range(n_boot):
        gs = rng.choice(ug, size=ug.size, replace=True)
        sample = np.concatenate([values[rng.choice(idx[g], size=idx[g].size, replace=True)] for g in gs])
        bs[b] = stat(sample)
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def paired_permutation_test(diff, groups=None, n_perm=10000, seed=0):
    """Sign-flip permutation test on paired differences; flips are applied per group when groups are given."""
    rng = np.random.default_rng(seed)
    d = np.asarray(diff, float)
    if groups is None:
        obs = d.mean(); signs = rng.choice([-1, 1], size=(n_perm, d.size))
        null = (signs * d).mean(1)
    else:
        groups = np.asarray(groups); ug = np.unique(groups)
        gm = np.array([d[groups == g].mean() for g in ug]); obs = gm.mean()
        signs = rng.choice([-1, 1], size=(n_perm, ug.size)); null = (signs * gm).mean(1)
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    return float(obs), float(p)


def cohen_dz(diff):
    d = np.asarray(diff, float); s = d.std(ddof=1)
    return float(d.mean() / s) if s > 0 else float("inf") * np.sign(d.mean()) if d.mean() != 0 else 0.0


def cliffs_delta(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return float((gt - lt) / (a.size * b.size))


def holm(pvals):
    p = np.asarray(pvals, float); m = p.size; order = np.argsort(p)
    adj = np.empty(m); running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i])); adj[i] = running
    return adj


def binom_upper(k, n, p):
    """P(X >= k) for X ~ Binomial(n, p)."""
    return float(stats.binom.sf(k - 1, n, p))


def wu_critical(M, N, alpha=0.05, F=255):
    """Wu et al. (2011) NPCR critical value and UACI acceptance interval (fractions)."""
    MN = M * N
    nstar = (F - stats.norm.ppf(1 - alpha) * np.sqrt(F / MN)) / (F + 1)
    mu = (F + 2) / (3 * F + 3)
    sig = np.sqrt((F + 2) * (F * F + 2 * F + 3) / (18 * (F + 1) ** 2 * MN * F))
    z = stats.norm.ppf(1 - alpha / 2)
    return float(nstar), (float(mu - z * sig), float(mu + z * sig))


def wu_z(M, N, value, which, F=255):
    """Standardised distance of an observed NPCR or UACI from its expectation for an ideal cipher (Wu et al., 2011)."""
    MN = M * N
    if which == "npcr":
        mu = F / (F + 1); sig = np.sqrt(F / ((F + 1) ** 2 * MN))
    else:
        mu = (F + 2) / (3 * F + 3); sig = np.sqrt((F + 2) * (F * F + 2 * F + 3) / (18 * (F + 1) ** 2 * MN * F))
    return float((value - mu) / sig)
