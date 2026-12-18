"""Exact key-to-state analysis (EKR) and numerical checks of the lemmas."""
import math
import numpy as np


def _sum_dist(k):
    """Distribution of the sum of k independent uniform bytes."""
    d = np.ones(256) / 256
    out = d.copy()
    for _ in range(k - 1):
        out = np.convolve(out, d)
    return out


def _entropies(p):
    p = np.asarray(p, float); p = p[p > 0]
    return {"count": int(p.size), "H0_bits": float(math.log2(p.size)), "H_shannon_bits": float(-(p * np.log2(p)).sum()),
            "H2_bits": float(-math.log2((p * p).sum())), "Hmin_bits": float(-math.log2(p.max()))}


def _combine(da, db, op):
    vals = {}
    ia = np.nonzero(da)[0]; ib = np.nonzero(db)[0]
    for a in ia:
        r = op(a, ib); pr = da[a] * db[ib]
        for v, q in zip(r.tolist(), pr.tolist()):
            vals[v] = vals.get(v, 0.0) + q
    return np.array(list(vals.values()))


def ekr_s3():
    s2, s3 = _sum_dist(2), _sum_dist(3)
    xor = lambda a, b: a ^ b; band = lambda a, b: a & b
    parts = {"alpha": _combine(s2, s3, xor), "beta": _combine(s2, s3, band), "epsilon": _combine(s2, s3, xor),
             "x1": _combine(s2, s3, band), "x2": _combine(s3, s3, xor), "x3": _combine(s3, s3, xor)}
    per = {k: _entropies(v) for k, v in parts.items()}
    tot = {m: sum(per[k][m] for k in per) for m in ["H0_bits", "H_shannon_bits", "H2_bits", "Hmin_bits"]}
    coll = math.prod(float((v ** 2).sum()) for v in parts.values())
    tot["birthday_images_50pct"] = float(math.sqrt(2 * math.log(2) / coll))
    tot["birthday_images_50pct_if_uniform_H0"] = float(math.sqrt(2 * math.log(2)) * 2 ** (tot["H0_bits"] / 2))
    return per, tot


def ekr_s4(n_maps=10, maps_per_channel=3):
    per_channel = 8.0                                   # XOR of ten uniform bytes is uniform on 256 values
    base = 3 * per_channel
    with_maps = base + 3 * maps_per_channel * math.log2(n_maps)
    return {"nominal_bits": 256 + 128, "state_bits_initial_values": base, "Hmin_bits_initial_values": base,
            "upper_bits_with_map_selection": with_maps}


def ekr_s5():
    mc_max = 15 * sum(10.0 ** -i for i in range(16)); bound = mc_max + 1.0
    count = math.floor(bound * 1e15) + 1
    per = math.log2(count)
    return {"nominal_bits": 384, "per_value_bits_upper": per, "three_values_bits_upper": 3 * per,
            "double_precision_bits_upper": 192.0, "note": "every value is a multiple of 1e-15 in [0, %.4f)" % bound}


def ekr_s6():
    s4 = _sum_dist(4); idx = np.arange(s4.size)
    m1 = np.mod(idx * 1e-3, 1.0); m5 = np.mod(idx * 1e-3, 0.5)
    funcs = {"x0": lambda a, b: a - b, "y0": lambda a, b: np.sqrt(a) - b, "z0": lambda a, b: np.log1p(np.abs(a - b)),
             "w0": lambda a, b: np.sin(np.pi * a) - np.cos(np.pi * b)}
    per = {}
    for k, f in funcs.items():
        V = np.round(f(m1[:, None], m5[None, :]), 12).ravel(); Pm = (s4[:, None] * s4[None, :]).ravel()
        u, inv = np.unique(V, return_inverse=True); p = np.bincount(inv, weights=Pm)
        per[k] = _entropies(p)
    tot = {m: sum(per[k][m] for k in per) for m in ["H0_bits", "H_shannon_bits", "H2_bits", "Hmin_bits"]}
    return per, tot


def uaci_coupling_checks(n=256):
    """Lemma 2: maximum E|X-Y| = n/2 for uniform marginals; attained iff X and Y lie in opposite halves."""
    x = np.arange(n)
    complement = np.mean(np.abs(x - (n - 1 - x))); shift = np.mean(np.abs(x - ((x + n // 2) % n)))
    rng = np.random.default_rng(0); lo = x[x < n // 2]; hi = x[x >= n // 2]
    y = np.empty(n, int); y[lo] = rng.permutation(hi); y[hi] = rng.permutation(lo)
    cross = np.mean(np.abs(x - y))
    same_half = x.copy(); same_half[lo] = rng.permutation(lo); same_half[hi] = rng.permutation(hi)
    return {"bound": n / 2, "complement": float(complement), "shift_half": float(shift), "random_cross_half": float(cross),
            "random_same_half": float(np.mean(np.abs(x - same_half))), "uaci_max": n / (2 * (n - 1))}


def lemma4_counterexample(P, seed=0):
    """Permutation-only cipher with independent keystreams: ciphertexts are not uniform, NPCR = 1 - sum h_v^2."""
    rng = np.random.default_rng(seed); flat = P.reshape(-1)
    c1 = flat[rng.permutation(flat.size)]; Q = flat.copy(); Q[0] ^= 1; c2 = Q[rng.permutation(flat.size)]
    h = np.bincount(flat, minlength=256) / flat.size
    return {"npcr_measured": float(np.mean(c1 != c2)), "npcr_predicted": float(1 - (h * h).sum()),
            "uaci_measured": float(np.mean(np.abs(c1.astype(int) - c2.astype(int))) / 255), "npcr_random_cipher": 1 - 1 / 256}


def ekr_s7():
    """S7: the plain-image hash enters the Lorenz state only through three XORs of digest bytes, each a uniform byte."""
    return {"nominal_bits": 256, "claimed_bits": 266, "hash_state_bits": 24.0, "Hmin_bits_hash_to_state": 24.0,
            "offsets_per_value": 256, "mask_period_bytes": 32}


def _dist_int(vals_probs):
    d = {}
    for v, q in vals_probs:
        d[v] = d.get(v, 0.0) + q
    return np.array(list(d.values()))


def ekr_s9():
    """S9: (x0, y0) depend on the 64 key bytes only through three byte sums (20, 24 and 20 bytes)."""
    s20, s24 = _sum_dist(20), _sum_dist(24)
    # x0 = S20a / 2^20, y0 = (16 S20a + S24 + 16 S20b) / 2^24 (mod 1 is inactive: every sum is below 2^20 or 2^24)
    a = np.nonzero(s20)[0]; b = np.nonzero(s24)[0]
    yb = {}
    for i in b:                                   # distribution of S24 + 16 S20b
        for j in a:
            yb[i + 16 * j] = yb.get(i + 16 * j, 0.0) + s24[i] * s20[j]
    yk = np.array(sorted(yb)); yp = np.array([yb[k] for k in yk])
    pair = (s20[a][:, None] * yp[None, :]).ravel()     # (S20a, S24 + 16 S20b) determine (x0, y0) one to one
    e = _entropies(pair)
    return {"claimed_bits": 1140, "map_state": e, "map_state_bits_Hmin": e["Hmin_bits"], "key_image_bits": 512}


def ekr_s10():
    """S10: the SHA-512 digest enters the state through six byte sums mod 256 and one 10-byte sum."""
    s10 = _sum_dist(10); idx = np.nonzero(s10)[0]
    # x1 = (10 wv1 + S10) / 2550 + sk1; wv1 uniform on 0..255
    d = {}
    for wv in range(256):
        for s in idx:
            k = 10 * wv + int(s); d[k] = d.get(k, 0.0) + s10[s] / 256
    e1 = _entropies(np.array(list(d.values())))
    tot = {m: e1[m] + 5 * 8.0 for m in ["H0_bits", "H_shannon_bits", "H2_bits", "Hmin_bits"]}
    return {"claimed_bits": 555, "x1": e1, "total_hash_to_state": tot}


def ekr_s11():
    """S11: each of the six PWLCM offsets is the sum of ten hexadecimal character codes divided by 1e7."""
    codes = np.array([ord(c) for c in "0123456789abcdef"]); d = np.zeros(codes.max() + 1); d[codes] = 1 / 16
    out = d.copy()
    for _ in range(9):
        out = np.convolve(out, d)
    e = _entropies(out)
    tot = {m: 6 * e[m] for m in ["H0_bits", "H_shannon_bits", "H2_bits", "Hmin_bits"]}
    return {"per_offset": e, "six_offsets": tot, "flip_bits": 1, "offset_range": [float(np.nonzero(out)[0].min() / 1e7), float(np.nonzero(out)[0].max() / 1e7)]}


def ekr_s14():
    """S14: the three initial values are the first three digest bytes divided by 255."""
    return {"claimed_bits_initial_values": 159, "claimed_total_bits": 228, "hash_state_bits": 24.0, "Hmin_bits": 24.0}


def double_count(lo, hi):
    """Number of IEEE-754 double-precision values x with lo <= x < hi (finite, lo >= 0 or hi <= 0 handled by symmetry)."""
    import struct
    b = lambda v: struct.unpack("<q", struct.pack("<d", float(v)))[0]
    if lo >= 0:
        return b(hi) - b(lo)
    if hi <= 0:
        return b(-lo) - b(-hi)
    return (b(-lo) - b(0.0)) + (b(hi) - b(0.0))


def state_upper_bounds():
    """Analytic upper bounds on reachable generator states counted as representable doubles (E9b)."""
    s10 = [double_count(0.0, 3.0 + 2.0 * j) for j in range(6)]          # x_j in [0, 3 + 2j)
    s10_bits = float(sum(math.log2(c) for c in s10) + 8)                  # plus the byte sum of the digest (SW)
    s12_per = double_count(-1.0, 1.0)                                     # tanh values in (-1, 1)
    return {"S10": {"per_value_bits": [math.log2(c) for c in s10], "digest_sum_bits": 8, "upper_bits": s10_bits,
                    "note": "six initial values x_j in [0, 3 + 2j) as doubles, plus sum(digest) mod 256"},
            "S12": {"per_value_bits": math.log2(s12_per), "upper_bits": 5 * math.log2(s12_per),
                    "note": "five tanh initial values in (-1, 1) as doubles"}}
