"""Entropy source analysis: camera model of the S1 pendulum, a subset of NIST SP 800-90B estimators, IID screening.

The camera model is a calibrated simulation. Its outputs describe the model, not the physical device.
"""
import bz2, math
import numpy as np

# ------------------------------------------------------------------ camera model of the S1 apparatus
L1, L2, M1, M2, G, C_DAMP = 0.25, 0.20, 0.05, 0.05, 9.81, 0.03
SCALE, CX, CY, K1 = 636.0, 791.0, 330.0, -0.03
R_RED, R_GREEN = 3.21, 3.12            # px, calibrated to 107,558 red and 65,920 green samples (8 releases)
_SS = (np.arange(3) + 0.5) / 3


def _deriv(s):
    t1, t2, w1, w2 = s; d = t1 - t2; den = 2 * M1 + M2 - M2 * np.cos(2 * t1 - 2 * t2)
    a1 = (-G * (2 * M1 + M2) * np.sin(t1) - M2 * G * np.sin(t1 - 2 * t2) - 2 * np.sin(d) * M2 * (w2 ** 2 * L2 + w1 ** 2 * L1 * np.cos(d))) / (L1 * den) - C_DAMP * w1
    a2 = (2 * np.sin(d) * (w1 ** 2 * L1 * (M1 + M2) + G * (M1 + M2) * np.cos(t1) + w2 ** 2 * L2 * M2 * np.cos(d))) / (L2 * den) - C_DAMP * w2
    return np.array([w1, w2, a1, a2])


def simulate_angles(n_pos, seed, fps=60, sub=20, T=13.0):
    rng = np.random.default_rng(seed)
    t1 = rng.uniform(np.deg2rad(60), np.deg2rad(170), n_pos) * rng.choice([-1, 1], n_pos)
    t2 = rng.uniform(np.deg2rad(60), np.deg2rad(170), n_pos) * rng.choice([-1, 1], n_pos)
    s = np.array([t1, t2, np.zeros(n_pos), np.zeros(n_pos)]); dt = 1.0 / (fps * sub); nst = int(T * fps * sub)
    th = np.empty((nst, 2, n_pos))
    for i in range(nst):
        th[i] = s[:2]; k1 = _deriv(s); k2 = _deriv(s + dt / 2 * k1); k3 = _deriv(s + dt / 2 * k2); k4 = _deriv(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return th


def _to_px(x, y):
    u, v = CX + SCALE * x, CY + SCALE * y
    xn, yn = (u - 640) / 640, (v - 360) / 640; r2 = xn * xn + yn * yn
    return 640 + 640 * xn * (1 + K1 * r2), 360 + 640 * yn * (1 + K1 * r2)


def _blob(px, py, r_px, gain, noise, rng, thr=0.5):
    x0, x1 = int(np.floor(px.min() - r_px - 2)), int(np.ceil(px.max() + r_px + 2)); y0, y1 = int(np.floor(py.min() - r_px - 2)), int(np.ceil(py.max() + r_px + 2))
    x0 -= x0 % 2; y0 -= y0 % 2
    X = np.arange(x0, x1 + 2)[None, :, None, None] + _SS[None, None, None, :]; Y = np.arange(y0, y1 + 2)[:, None, None, None] + _SS[None, None, :, None]
    cov = np.zeros((Y.shape[0], X.shape[1]))
    for xk, yk in zip(px, py):
        cov += (((X - xk) ** 2 + (Y - yk) ** 2) <= r_px * r_px).mean(axis=(2, 3))
    sig = gain * cov / len(px) + rng.normal(0, noise, cov.shape)
    h, w = (sig.shape[0] // 2) * 2, (sig.shape[1] // 2) * 2; sig = sig[:h, :w]
    blk = sig.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)); mask = np.repeat(np.repeat(blk, 2, 0), 2, 1) > thr
    yy, xx = np.nonzero(mask); xs, ys = xx + x0, yy + y0; ok = (xs >= 0) & (xs < 1280) & (ys >= 0) & (ys < 720)
    return xs[ok], ys[ok]


def camera_stream(n_pos=8, seed=11, fps=60, exposure=1 / 120, noise=0.06, r_scale=1.0, flicker=0.08):
    """Return the coordinate stream (x, y per recorded blob pixel, frame order) and per-colour sample counts."""
    sub = 20; th = simulate_angles(n_pos, seed, fps=fps, sub=sub); rng = np.random.default_rng(seed + 1)
    ex = max(1, int(round(exposure * fps * sub))); coords = []; nR = nG = 0
    for p in range(n_pos):
        for f in range(4 * fps, 13 * fps):
            sl = slice(f * sub, f * sub + ex); a, b = th[sl, 0, p], th[sl, 1, p]
            x1, y1 = L1 * np.sin(a), L1 * np.cos(a); x2, y2 = x1 + L2 * np.sin(b), y1 + L2 * np.cos(b)
            gain = 1 + flicker * np.sin(2 * np.pi * 100 * f / fps + 0.7)
            rx, ry = _blob(*_to_px(x1, y1), R_RED * r_scale, gain, noise, rng); gx, gy = _blob(*_to_px(x2, y2), R_GREEN * r_scale, gain, noise, rng)
            nR += rx.size; nG += gx.size
            coords.append(np.c_[np.r_[rx, gx], np.r_[ry, gy]].ravel())
    return np.concatenate(coords).astype(np.int64), nR, nG


# ------------------------------------------------------------------ SP 800-90B estimators (subset)
def _pu(p, N):
    return min(1.0, p + 2.576 * math.sqrt(p * (1 - p) / (N - 1)))


def mcv(s):
    _, c = np.unique(s, return_counts=True); return -math.log2(_pu(c.max() / s.size, s.size))


def t_tuple(s, cutoff=35, tmax=16):
    s = np.asarray(s); N = s.size; best = 0.0
    for t in range(1, tmax + 1):
        if N - t + 1 <= 0: break
        view = np.lib.stride_tricks.sliding_window_view(s, t)
        _, c = np.unique(view, axis=0, return_counts=True)
        if c.max() < cutoff: break
        best = max(best, (c.max() / (N - t + 1)) ** (1 / t))
    return -math.log2(_pu(best, N)) if best > 0 else float("nan")


def _local(r, N, lo=1e-9):
    """SP 800-90B local bound: p such that the longest run of correct predictions r has probability 0.99."""
    if r == 0: return 0.0
    def prob(p):
        q = 1 - p; x = 1.0
        for _ in range(20):
            x = 1 + q * p ** r * x ** (r + 1)
        num = (1 - p * x) / ((r + 1 - r * x) * q)
        if num <= 0:
            return -math.inf
        return math.log(num) - (N + 1) * math.log(x)        # log-probability, avoids overflow of x ** (N + 1)
    a, b = lo, 1 - 1e-12
    for _ in range(60):
        m = (a + b) / 2
        if prob(m) > math.log(0.99): a = m
        else: b = m
    return a


def _predictor_entropy(correct, k):
    c = np.asarray(correct, bool); N = c.size; pg = _pu(c.mean(), N) if c.mean() > 0 else 1 - 0.01 ** (1 / N)
    runs = np.diff(np.where(np.concatenate(([True], ~c, [True])))[0]) - 1; r = int(runs.max()) if runs.size else 0
    return -math.log2(max(pg, _local(r, N), 1.0 / k))


def lag_predictor(s, D=128):
    s = np.asarray(s); N = s.size; k = len(np.unique(s))
    M = np.stack([np.r_[np.zeros(d + 1, bool), s[d + 1:] == s[:-d - 1]] for d in range(D)])
    cs = np.cumsum(M, axis=1); prev = np.concatenate([np.zeros((D, 1), np.int64), cs[:, :-1]], 1)
    best = D - 1 - np.argmax(prev[::-1], axis=0)
    return _predictor_entropy(M[best, np.arange(N)][D + 1:], k)


def multi_mcw(s, windows=(63, 255, 1023, 4095)):
    s = np.asarray(s); N = s.size; k = len(np.unique(s)); w0 = windows[-1]
    preds = []
    for w in windows:
        pr = np.full(N, -1, np.int64)
        vals, inv = np.unique(s, return_inverse=True); cnt = np.zeros(vals.size, np.int64)
        for i in range(N):
            if i >= w:
                pr[i] = vals[int(np.argmax(cnt))]; cnt[inv[i - w]] -= 1
            cnt[inv[i]] += 1
        preds.append(pr)
    score = np.zeros(len(windows)); correct = []
    for i in range(w0, N):
        j = int(np.argmax(score[::-1])); j = len(windows) - 1 - j
        correct.append(preds[j][i] == s[i])
        for t in range(len(windows)):
            if preds[t][i] == s[i]: score[t] += 1
    return _predictor_entropy(correct, k)


def markov_bits(bits):
    """SP 800-90B 6.3.3 Markov estimate for binary data (per bit)."""
    b = np.asarray(bits, np.int64); N = b.size
    p1 = b.mean(); p0 = 1 - p1
    t = np.bincount(b[:-1] * 2 + b[1:], minlength=4).astype(float)
    n0 = max(t[0] + t[1], 1); n1 = max(t[2] + t[3], 1)
    P = np.array([[t[0] / n0, t[1] / n0], [t[2] / n1, t[3] / n1]])
    seqs = [p0 * P[0, 0] ** 127, p0 * P[0, 1] ** 64 * P[1, 0] ** 63, p0 * P[0, 1] * P[1, 1] ** 126, p1 * P[1, 0] * P[0, 0] ** 126,
            p1 * P[1, 0] ** 64 * P[0, 1] ** 63, p1 * P[1, 1] ** 127]
    return min(-math.log2(max(seqs)) / 128, 1.0)


def estimate_symbols(s, fast=False):
    """Return the individual estimates and their minimum (bits per sample)."""
    s = np.asarray(s)
    est = {"MCV": mcv(s), "t-tuple": t_tuple(s), "Lag": lag_predictor(s)}
    if not fast:
        est["MultiMCW"] = multi_mcw(s[:min(s.size, 60000)])
    vals = [v for v in est.values() if not (isinstance(v, float) and math.isnan(v))]
    est["min"] = float(min(vals)); return est


# ------------------------------------------------------------------ IID screening (reduced permutation testing, SP 800-90B 5.1)
def _iid_stats(s):
    s = np.asarray(s, float); d = np.sign(np.diff(s)); d = d[d != 0]
    runs = np.diff(np.where(np.concatenate(([True], d[1:] != d[:-1], [True])))[0]) if d.size else np.array([0])
    return np.array([np.abs(np.cumsum(s - s.mean())).max(), runs.size, runs.max(), max((d > 0).sum(), (d < 0).sum()),
                     np.sum(s[:-1] * s[1:]), len(bz2.compress(np.asarray(s, np.int64).astype(np.int32).tobytes()))])


def iid_screen(s, n_perm=200, seed=0):
    """Rank of each statistic of the original sequence among n_perm shuffles; extreme ranks reject the IID hypothesis."""
    rng = np.random.default_rng(seed); s = np.asarray(s)
    t0 = _iid_stats(s); T = np.array([_iid_stats(rng.permutation(s)) for _ in range(n_perm)])
    lower = (T < t0).sum(0); upper = (T > t0).sum(0)
    names = ["excursion", "directional_runs", "longest_directional_run", "increases_decreases", "covariance", "compression"]
    rejected = [(lo <= 0.005 * n_perm) or (up <= 0.005 * n_perm) for lo, up in zip(lower, upper)]
    return {n: {"below": int(lo), "above": int(up), "reject": bool(r)} for n, lo, up, r in zip(names, lower, upper, rejected)}
