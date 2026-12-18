"""NIST SP 800-22 Rev. 1a statistical tests, implemented from the specification (single-sequence p-values).

Multi-sequence evaluation (pass proportion and p-value uniformity) is provided by evaluate_streams().
"""
import math
import numpy as np
from scipy.special import erfc, gammaincc
from scipy.stats import norm, kstest


def _win(e, m):
    n = e.size; w = np.zeros(n - m + 1, dtype=np.int64)
    for i in range(m):
        w = (w << 1) | e[i:n - m + 1 + i]
    return w


def frequency(e):
    return erfc(abs((2 * e.astype(np.int64) - 1).sum()) / math.sqrt(e.size) / math.sqrt(2))


def block_frequency(e, M=128):
    N = e.size // M; pi = e[:N * M].reshape(N, M).mean(1)
    return gammaincc(N / 2, 4 * M * ((pi - 0.5) ** 2).sum() / 2)


def runs(e):
    n = e.size; pi = e.mean()
    if abs(pi - 0.5) >= 2 / math.sqrt(n): return 0.0
    V = 1 + np.count_nonzero(e[1:] != e[:-1])
    return erfc(abs(V - 2 * n * pi * (1 - pi)) / (2 * math.sqrt(2 * n) * pi * (1 - pi)))


def longest_run(e):
    if e.size >= 750000: M, lo, hi, pi = 10000, 10, 16, [0.0882, 0.2092, 0.2483, 0.1933, 0.1208, 0.0675, 0.0727]
    else: M, lo, hi, pi = 128, 4, 9, [0.1174, 0.2430, 0.2493, 0.1752, 0.1027, 0.1124]
    pi = np.array(pi); K = len(pi) - 1; N = e.size // M; v = np.zeros(K + 1)
    for b in e[:N * M].reshape(N, M):
        d = np.diff(np.concatenate(([0], b, [0])).astype(np.int8)); st = np.where(d == 1)[0]; en = np.where(d == -1)[0]
        L = (en - st).max() if st.size else 0; v[min(max(L, lo), hi) - lo] += 1
    return gammaincc(K / 2, ((v - N * pi) ** 2 / (N * pi)).sum() / 2)


def _rank(rows):
    rows = list(rows); r = 0
    for bit in range(31, -1, -1):
        piv = next((i for i in range(r, len(rows)) if rows[i] >> bit & 1), None)
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i] >> bit & 1: rows[i] ^= rows[r]
        r += 1
    return r


def rank(e):
    N = e.size // 1024
    w = np.packbits(e[:N * 1024].reshape(N * 32, 32), axis=1).astype(np.uint64)
    ints = ((w[:, 0] << 24) | (w[:, 1] << 16) | (w[:, 2] << 8) | w[:, 3]).reshape(N, 32)
    rk = np.array([_rank([int(x) for x in m]) for m in ints]); F = (rk == 32).sum(); F1 = (rk == 31).sum()
    chi = (F - 0.2888 * N) ** 2 / (0.2888 * N) + (F1 - 0.5776 * N) ** 2 / (0.5776 * N) + (N - F - F1 - 0.1336 * N) ** 2 / (0.1336 * N)
    return math.exp(-chi / 2)


def dft(e):
    n = e.size; Mx = np.abs(np.fft.fft(2 * e.astype(float) - 1))[:n // 2]
    T = math.sqrt(math.log(1 / 0.05) * n); N0 = 0.95 * n / 2; N1 = (Mx < T).sum()
    return erfc(abs((N1 - N0) / math.sqrt(n * 0.95 * 0.05 / 4)) / math.sqrt(2))


TEMPL = [t for t in range(512) if all([(t >> (8 - i)) & 1 for i in range(9)][:k] != [(t >> (8 - i)) & 1 for i in range(9)][9 - k:] for k in range(1, 9))]


def non_overlapping(e, m=9, N=8):
    M = e.size // N; mu = (M - m + 1) / 2 ** m; s2 = M * (1 / 2 ** m - (2 * m - 1) / 2 ** (2 * m))
    W = np.stack([np.bincount(_win(e[j * M:(j + 1) * M], m), minlength=2 ** m) for j in range(N)])
    return np.array([gammaincc(N / 2, ((W[:, t] - mu) ** 2 / s2).sum() / 2) for t in TEMPL])


def overlapping(e, m=9, M=1032):
    N = e.size // M; pi = np.array([0.364091, 0.185659, 0.139381, 0.100571, 0.0704323, 0.139865]); v = np.zeros(6)
    for b in e[:N * M].reshape(N, M): v[min((_win(b, m) == 2 ** m - 1).sum(), 5)] += 1
    return gammaincc(5 / 2, ((v - N * pi) ** 2 / (N * pi)).sum() / 2)


def universal(e):
    n = e.size
    if n >= 904960: L, ex, var = 7, 6.1962507, 3.125
    elif n >= 387840: L, ex, var = 6, 5.2177052, 2.954
    else: return None
    Q = 10 * 2 ** L; K = n // L - Q; blocks = _win(e[:(Q + K) * L], L)[::L]; T = np.zeros(2 ** L, dtype=np.int64)
    for i in range(Q): T[blocks[i]] = i + 1
    s = 0.0
    for i in range(Q, Q + K): s += math.log2(i + 1 - T[blocks[i]]); T[blocks[i]] = i + 1
    c = 0.7 - 0.8 / L + (4 + 32 / L) * K ** (-3 / L) / 15
    return erfc(abs(s / K - ex) / (math.sqrt(2) * c * math.sqrt(var / K)))


def _bm(bits):
    n = len(bits); c = [0] * n; b = [0] * n; c[0] = b[0] = 1; L = 0; m = -1
    for N_ in range(n):
        d = bits[N_]
        for i in range(1, L + 1): d ^= c[i] & bits[N_ - i]
        if d:
            t = c[:]
            for i in range(0, n - N_ + m): c[N_ - m + i] ^= b[i]
            if L <= N_ / 2: L = N_ + 1 - L; m = N_; b = t
    return L


def linear_complexity(e, M=500):
    N = e.size // M; mu = M / 2 + (9 + (-1) ** (M + 1)) / 36 - (M / 3 + 2 / 9) / 2 ** M
    pi = np.array([0.010417, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833]); v = np.zeros(7)
    for b in e[:N * M].reshape(N, M):
        T = (-1) ** M * (_bm(b.tolist()) - mu) + 2 / 9
        v[0 if T <= -2.5 else 1 if T <= -1.5 else 2 if T <= -0.5 else 3 if T <= 0.5 else 4 if T <= 1.5 else 5 if T <= 2.5 else 6] += 1
    return gammaincc(3, ((v - N * pi) ** 2 / (N * pi)).sum() / 2)


def _psi2(e, m):
    if m <= 0: return 0.0
    n = e.size; cnt = np.bincount(_win(np.concatenate([e, e[:m - 1]]), m), minlength=2 ** m)
    return (2 ** m / n) * (cnt.astype(float) ** 2).sum() - n


def serial(e):
    m = min(16, int(math.log2(e.size)) - 3); p0, p1, p2 = _psi2(e, m), _psi2(e, m - 1), _psi2(e, m - 2)
    return gammaincc(2 ** (m - 2), (p0 - p1) / 2), gammaincc(2 ** (m - 3), (p0 - 2 * p1 + p2) / 2)


def approximate_entropy(e):
    n = e.size; m = min(10, int(math.log2(n)) - 6)
    def phi(mm):
        c = np.bincount(_win(np.concatenate([e, e[:mm - 1]]), mm), minlength=2 ** mm) / n; c = c[c > 0]
        return (c * np.log(c)).sum()
    return gammaincc(2 ** (m - 1), 2 * n * (math.log(2) - (phi(m) - phi(m + 1))) / 2)


def cumulative_sums(e):
    n = e.size; X = 2 * e.astype(np.int64) - 1; out = []
    for seq in (X, X[::-1]):
        z = np.abs(np.cumsum(seq)).max(); sq = math.sqrt(n)
        k = np.arange(int((-n / z + 1) // 4), int((n / z - 1) // 4) + 1); s1 = (norm.cdf((4 * k + 1) * z / sq) - norm.cdf((4 * k - 1) * z / sq)).sum()
        k = np.arange(int((-n / z - 3) // 4), int((n / z - 1) // 4) + 1); s2 = (norm.cdf((4 * k + 3) * z / sq) - norm.cdf((4 * k + 1) * z / sq)).sum()
        out.append(1 - s1 + s2)
    return tuple(out)


def random_excursions(e, variant=False):
    S = np.concatenate([[0], np.cumsum(2 * e.astype(np.int64) - 1), [0]]); z = np.where(S == 0)[0]; J = len(z) - 1
    if J < 500: return None
    if variant:
        return np.array([erfc(abs((S == x).sum() - J) / math.sqrt(2 * J * (4 * abs(x) - 2))) for x in [*range(-9, 0), *range(1, 10)]])
    cyc = np.repeat(np.arange(J), np.diff(z)); Sc = S[:z[-1]]; ps = []
    for x in [-4, -3, -2, -1, 1, 2, 3, 4]:
        v = np.bincount(np.minimum(np.bincount(cyc[Sc == x], minlength=J), 5), minlength=6)[:6]; ax = abs(x)
        pi = np.array([1 - 1 / (2 * ax)] + [1 / (4 * x * x) * (1 - 1 / (2 * ax)) ** (k - 1) for k in range(1, 5)] + [1 / (2 * ax) * (1 - 1 / (2 * ax)) ** 4])
        ps.append(gammaincc(5 / 2, ((v - J * pi) ** 2 / (J * pi)).sum() / 2))
    return np.array(ps)


TESTS = ["Frequency", "BlockFrequency", "Runs", "LongestRun", "Rank", "DFT", "NonOverlappingTemplate", "OverlappingTemplate",
         "Universal", "LinearComplexity", "Serial", "ApproximateEntropy", "CumulativeSums", "RandomExcursions", "RandomExcursionsVariant"]


def all_pvalues(e):
    """Return {test: list of p-values or None when not applicable}."""
    out = {"Frequency": [frequency(e)], "BlockFrequency": [block_frequency(e)], "Runs": [runs(e)], "LongestRun": [longest_run(e)],
           "Rank": [rank(e)], "DFT": [dft(e)], "NonOverlappingTemplate": list(non_overlapping(e)), "OverlappingTemplate": [overlapping(e)],
           "LinearComplexity": [linear_complexity(e)], "Serial": list(serial(e)), "ApproximateEntropy": [approximate_entropy(e)],
           "CumulativeSums": list(cumulative_sums(e))}
    u = universal(e); out["Universal"] = None if u is None else [u]
    r = random_excursions(e); out["RandomExcursions"] = None if r is None else list(r)
    rv = random_excursions(e, True); out["RandomExcursionsVariant"] = None if rv is None else list(rv)
    return out


def evaluate_streams(seqs, alpha=0.01, return_pvalues=False):
    """Multi-sequence assessment (SP 800-22 Sec. 4.2.1): for every sub-test, the proportion of applicable sequences
    with p >= alpha is compared with the bound (1 - alpha) - 3 sqrt(alpha (1 - alpha) / m), m = applicable sequences.
    Decision per test: with k <= 3 sub-tests every sub-test must reach the bound; with k > 3 sub-tests, the number of
    sub-tests reaching the bound must not fall below the 0.1% quantile of its binomial distribution under H0
    (sub-tests of NonOverlappingTemplate, RandomExcursions(Variant) and Serial are treated as exchangeable).
    Uniformity of p-values is summarised by the median Kolmogorov-Smirnov p over sub-tests (the chi-square rule of the
    standard needs at least 55 sequences)."""
    from scipy.stats import binom
    res = {t: [] for t in TESTS}
    for e in seqs:
        pv = all_pvalues(e)
        for t in TESTS:
            res[t].append(pv[t])
    out = {}
    for t in TESTS:
        app = [p for p in res[t] if p is not None]
        if not app:
            out[t] = {"applicable": 0}; continue
        P = np.array(app, float); m = P.shape[0]; k = P.shape[1]
        lower = (1 - alpha) - 3 * math.sqrt(alpha * (1 - alpha) / m)
        props = np.mean(P >= alpha, axis=0)
        meet = int(np.sum(props >= lower))
        max_fail = m - math.ceil(lower * m - 1e-12)                     # failures allowed per sub-test
        q = float(binom.cdf(max_fail, m, alpha))                        # P(sub-test reaches the bound | H0)
        need = k if k <= 3 else int(binom.ppf(0.001, k, q))
        ks = float(np.median([kstest(P[:, j], "uniform").pvalue for j in range(k)])) if m >= 10 else float("nan")
        out[t] = {"applicable": int(m), "subtests": int(k), "pass_proportion_min": float(props.min()),
                  "pass_proportion_median": float(np.median(props)), "lower_bound": lower, "subtests_meeting_bound": meet / k,
                  "subtests_required": need, "p_meet_H0": q, "ks_uniformity_p_median": ks, "passed": bool(meet >= need)}
        if return_pvalues:
            out[t]["pvalues"] = P.tolist()
    return out
