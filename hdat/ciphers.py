"""Re-implementations of the fourteen audited schemes (S1-S14) with interchangeable components.

Each scheme is split into the four components of HDAT (Definition 1):
    h : hash / plaintext-dependent derivation      digest(P, key)
    g : key-to-state map                           state(key, digest)
    G : keystream generator                        chaos(state) -> Source
    E : permutation-diffusion structure            encrypt(P, source, digest)
Components follow the published descriptions; where a publication leaves an operation
unspecified, the stand-in is documented in ASSUMPTIONS (reproduction matrix, Supplement S2).
"""
import hashlib, math, os
import numpy as np

# =========================================================================== sources
class Source:
    """Deterministic stream of floats. raw(n) returns n floats; chaotic sources return raw map values."""
    chaotic = False
    def raw(self, n):
        raise NotImplementedError


class PCGSource(Source):
    def __init__(self, seed_bytes):
        self.rng = np.random.default_rng(int.from_bytes(hashlib.sha256(bytes(seed_bytes)).digest(), "big"))
    def raw(self, n):
        return self.rng.random(n)


class SHACounterSource(Source):
    def __init__(self, seed_bytes, algo="sha256"):
        self.seed = bytes(seed_bytes); self.algo = algo; self.ctr = 0
    def raw(self, n):
        h = getattr(hashlib, self.algo); d = h().digest_size // 8
        blocks = []
        need = (n + d - 1) // d
        for _ in range(need):
            blocks.append(h(self.seed + self.ctr.to_bytes(8, "big")).digest()); self.ctr += 1
        v = np.frombuffer(b"".join(blocks), dtype=">u8")[:n].astype(np.float64)
        return v / 2.0 ** 64


class URandomSource(Source):
    def raw(self, n):
        return (np.frombuffer(os.urandom(8 * n), dtype=">u8").astype(np.float64)) / 2.0 ** 64


class ConstantSource(Source):
    def raw(self, n):
        return np.zeros(n)


def frac(x, scale=1e10):
    x = np.abs(np.asarray(x, dtype=np.float64)) * scale
    return x - np.floor(x)


def q8(x, chaotic):
    """Byte quantisation: floor(mod(1e10*|x|, 256)) for chaotic values, floor(256*u) for uniform ones."""
    if chaotic:
        return np.floor(np.mod(np.abs(np.asarray(x)) * 1e10, 256)).astype(np.int64)
    return np.floor(np.asarray(x) * 256).astype(np.int64) % 256


def unif(x, chaotic):
    return frac(x) if chaotic else np.asarray(x, float)


# =========================================================================== DNA helpers (Lemma 5)
# bits encoded by base, for bases ordered A, C, G, T (Watson-Crick rules 1..8)
_RULE_BITS = {1: (0, 1, 2, 3), 2: (0, 2, 1, 3), 3: (1, 0, 3, 2), 4: (1, 3, 0, 2),
              5: (2, 0, 3, 1), 6: (2, 3, 0, 1), 7: (3, 1, 2, 0), 8: (3, 2, 1, 0)}
_RULE_INV = {r: np.argsort(np.array(b)) for r, b in _RULE_BITS.items()}
ADD = lambda a, b: (a + b) & 3
SUB = lambda a, b: (a - b) & 3
XOR = lambda a, b: a ^ b


def dna_encode(P, rule):
    P = np.asarray(P, np.int64)
    sym = np.stack([(P >> (6 - 2 * k)) & 3 for k in range(4)], -1).reshape(P.shape[0], -1)
    return _RULE_INV[rule][sym]


def dna_decode(B, rule):
    bits = np.array(_RULE_BITS[rule])[B]
    B4 = bits.reshape(B.shape[0], -1, 4)
    return ((B4[..., 0] << 6) | (B4[..., 1] << 4) | (B4[..., 2] << 2) | B4[..., 3]).astype(np.int64)


# =========================================================================== base class
class Scheme:
    name = "S?"; color = False; has_plaintext_hash = True
    def digest(self, P, key):
        return hashlib.sha256(np.ascontiguousarray(P).tobytes()).digest()
    def digest_free(self, key):
        return bytes(key)[:32].ljust(32, b"\0")          # key bytes take the place of the digest
    def state(self, key, dig):
        raise NotImplementedError
    def chaos(self, st):
        raise NotImplementedError
    def encrypt(self, P, src, dig):
        raise NotImplementedError
    decrypt = None


# =========================================================================== S1 Cryptoswing (improved cipher, Alg. 3)
class PendulumSource(Source):
    """Numerically integrated double pendulums (RK4), the reference variant of S1; batch-parallel."""
    chaotic = True
    def __init__(self, seed, P=1024, dt=0.01, transient=200):
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(b"init" + bytes(seed)).digest()[:8], "big"))
        self.s = np.array([rng.uniform(1.6, 3.0, P) * rng.choice([-1, 1], P), rng.uniform(1.6, 3.0, P) * rng.choice([-1, 1], P),
                           np.zeros(P), np.zeros(P)])
        self.dt = dt
        for _ in range(transient):
            self._step()
    @staticmethod
    def _d(s, l1=0.25, l2=0.20, m1=0.05, m2=0.05, g=9.81):
        t1, t2, w1, w2 = s; d = t1 - t2; den = 2 * m1 + m2 - m2 * np.cos(2 * t1 - 2 * t2)
        a1 = (-g * (2 * m1 + m2) * np.sin(t1) - m2 * g * np.sin(t1 - 2 * t2) - 2 * np.sin(d) * m2 * (w2 ** 2 * l2 + w1 ** 2 * l1 * np.cos(d))) / (l1 * den)
        a2 = (2 * np.sin(d) * (w1 ** 2 * l1 * (m1 + m2) + g * (m1 + m2) * np.cos(t1) + w2 ** 2 * l2 * m2 * np.cos(d))) / (l2 * den)
        return np.array([w1, w2, a1, a2])
    def _step(self):
        s, h = self.s, self.dt
        k1 = self._d(s); k2 = self._d(s + h / 2 * k1); k3 = self._d(s + h / 2 * k2); k4 = self._d(s + h * k3)
        self.s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    def raw(self, n):
        out = []; got = 0
        while got < n:
            self._step(); out.append(self.s[0]); out.append(self.s[1]); got += 2 * self.s.shape[1]
        return np.concatenate(out)[:n]


class S1(Scheme):
    name = "S1"; color = True; has_plaintext_hash = False
    def digest(self, P, key):          # S1 does not hash the plaintext; the key is SHA-256(pool) XOR OS generator
        return bytes(32)
    def state(self, key, dig):
        return bytes(a ^ b for a, b in zip(bytes(key)[:32], dig))
    def chaos(self, st):
        return PendulumSource(st)
    def _ks(self, src, n):
        L = 3 * n; nb = (L + 255) // 256; c = src.chaotic
        r = src.raw(2 * n + 3 * (2 + nb * 256))
        p1 = np.argsort(unif(r[:n], c), kind="stable"); p2 = np.argsort(unif(r[n:2 * n], c), kind="stable"); o = 2 * n
        rounds = []
        for _ in range(3):
            ivf, ivb = q8(r[o:o + 2], c); o += 2
            sb = np.argsort(unif(r[o:o + nb * 256], c).reshape(nb, 256), axis=1, kind="stable"); o += nb * 256
            rounds.append((int(ivf), int(ivb), sb.tolist()))
        return p1, p2, rounds
    @staticmethod
    def _mix(px):
        r, g, b = [px[:, i].astype(np.int64) for i in range(3)]; r1 = (r + g) % 256; g1 = (g + b) % 256; b1 = (b + r1) % 256
        return np.stack([r1, g1, b1], 1)
    @staticmethod
    def _unmix(px):
        r1, g1, b1 = [px[:, i].astype(np.int64) for i in range(3)]; b = (b1 - r1) % 256; g = (g1 - b) % 256; r = (r1 - g) % 256
        return np.stack([r, g, b], 1)
    def encrypt(self, P, src, dig):
        H, W, _ = P.shape; n = H * W; p1, p2, rounds = self._ks(src, n)
        a = self._mix(P.reshape(n, 3)[p1]).ravel().tolist(); L = len(a)
        for ivf, ivb, S in rounds:
            prev = ivf
            for i in range(L):
                prev = S[i >> 8][a[i] ^ prev]; a[i] = prev
            prev = ivb
            for i in range(L - 1, -1, -1):
                prev = S[i >> 8][a[i] ^ prev]; a[i] = prev
        return np.array(a, np.uint8).reshape(n, 3)[p2].reshape(H, W, 3)
    def decrypt(self, C, src, dig):
        H, W, _ = C.shape; n = H * W; p1, p2, rounds = self._ks(src, n)
        px = np.empty((n, 3), np.int64); px[p2] = C.reshape(n, 3); c = px.ravel().tolist(); L = len(c)
        for ivf, ivb, S in reversed(rounds):
            inv = [np.argsort(s).tolist() for s in S]
            m = [0] * L
            for i in range(L):
                m[i] = inv[i >> 8][c[i]] ^ (c[i + 1] if i + 1 < L else ivb)
            p = [0] * L
            for i in range(L):
                p[i] = inv[i >> 8][m[i]] ^ (m[i - 1] if i > 0 else ivf)
            c = p
        px = self._unmix(np.array(c, np.int64).reshape(n, 3)); out = np.empty_like(px); out[p1] = px
        return out.reshape(H, W, 3).astype(np.uint8)


# =========================================================================== S2 Chai et al. (2D logistic + DNA)
class Logistic2DSource(Source):
    chaotic = True
    def __init__(self, u1, u2, l1, l2, x, y, transient=500):
        self.p = (u1, u2, l1, l2); self.x, self.y = x, y
        for _ in range(transient):
            self._step()
    def _step(self):
        u1, u2, l1, l2 = self.p; x, y = self.x, self.y
        x2 = u1 * x * (1 - x) + l1 * y * y
        y2 = u2 * y * (1 - y) + l2 * (x * x + x * y)
        self.x, self.y = x2 % 1.0, y2 % 1.0
    def raw(self, n):
        out = np.empty(n); i = 0
        while i < n:
            self._step(); out[i] = self.x
            if i + 1 < n: out[i + 1] = self.y
            i += 2
        return out


class S2(Scheme):
    name = "S2"; color = False
    BASE = (3.0145, 2.8469, 0.189, 0.1409, 0.621, 0.456)
    def digest(self, P, key):
        P = np.asarray(P, np.int64); bp = [(P >> b) & 1 for b in range(8)]
        D = [bp[0] * 2 + bp[4], bp[1] * 2 + bp[5], bp[2] * 2 + bp[6], bp[3] * 2 + bp[7]]
        hd = [int((D[i] != D[j]).sum()) for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]]
        return hashlib.sha256(P.astype(np.uint8).tobytes()).digest() + b"".join(h.to_bytes(4, "big") for h in hd)
    def digest_free(self, key):
        return bytes(key)[:32] + bytes(24)
    def state(self, key, dig):
        k = dig[:32]; kb = bytes(key)
        t = [((self.BASE[i] + kb[i] / 2560.0) + sum(k[4 * i:4 * i + 4]) / 1024.0) % 1.0 for i in range(6)]   # assumption for Eq. (4)
        p1 = (2.75 + 0.65 * t[0], 2.75 + 0.7 * t[1], 0.15 + 0.06 * t[2], 0.13 + 0.02 * t[3], t[4], t[5])
        hd = [int.from_bytes(dig[32 + 4 * i:36 + 4 * i], "big") for i in range(6)]
        return {"p1": p1, "hd": hd, "rules": (k[0] * 100 % 8 + 1, hd[5] % 8 + 1, k[31] * 1000 % 8 + 1)}
    def chaos(self, st):
        return ("chaos", st)
    def _sources(self, src, st, MN):
        if isinstance(src, tuple):
            p1 = st["p1"]; hd = st["hd"]
            s_perm = Logistic2DSource(*p1)
            u1, u2, l1, l2, x0, y0 = p1
            p2 = (2.75 + 0.65 * ((u1 + hd[0] / MN) % 1), 2.75 + 0.7 * ((u2 + hd[1] / MN) % 1), 0.15 + 0.06 * ((l1 + hd[2] / MN) % 1),
                  0.13 + 0.02 * ((l2 + hd[3] / MN) % 1), (x0 + hd[4] / MN) % 1, (y0 + hd[5] / MN) % 1)
            return s_perm, Logistic2DSource(*p2), True
        return src, src, src.chaotic
    def encrypt(self, P, src, dig):
        st = self.state(self._key, dig); M, N = P.shape
        s_perm, s_diff, c = self._sources(src, st, M * N)
        l1, l2, l3 = st["rules"]
        Z = dna_encode(P, l1); q = max(M, 4 * N)
        r = s_perm.raw(2 * q); s1 = np.floor(unif(r[0::2], c) * 4 * N).astype(int) % (4 * N); s2 = np.floor(unif(r[1::2], c) * M).astype(int) % M
        for i in range(M):                                   # row circular permutation (four cases)
            right = (s1[i] < 2 * N) == (s2[i] < M / 2)
            Z[i] = np.roll(Z[i], s1[i] if right else -s1[i])
        for j in range(4 * N):                               # column circular permutation
            up = (s1[j] < 2 * N) == (s2[j] < M / 2)
            Z[:, j] = np.roll(Z[:, j], -s2[j] if up else s2[j])
        kb = q8(s_diff.raw(M * N), c).reshape(M, N)
        K = dna_encode(kb, l2)
        RULES = [(ADD, SUB), (SUB, ADD), (ADD, XOR), (XOR, ADD), (SUB, XOR), (XOR, SUB)]
        C = np.empty_like(Z); prev = np.zeros(M, np.int64); qd = np.arange(M) % 6
        for j in range(4 * N):
            v = np.select([qd == t for t in range(6)], [RULES[t][0](Z[:, j], K[:, j]) for t in range(6)])
            prev = np.select([qd == t for t in range(6)], [RULES[t][1](v, prev) for t in range(6)]); C[:, j] = prev
        return dna_decode(C, l3).astype(np.uint8)


# =========================================================================== S3 Wu et al. (NCA-map CML + DNA)
class NCACMLSource(Source):
    """NCA map (Eq. 2) on a three-site coupled map lattice (Eq. 1) with periodic boundary."""
    chaotic = True
    def __init__(self, a, b, e, x1, x2, x3, l0=1000):
        self.a, self.b, self.e = a, b, e; self.x = [x1, x2, x3]
        # NCA map of Gao et al. (2006) as used in Eq. (2): lambda = (1 - b^-4) cot(a/(1+b)) (1+1/b)^b, y' = lambda tan(a y)(1-y)^b
        self.k = (1.0 - b ** -4.0) * (1.0 / math.tan(a / (1 + b))) * (1 + 1 / b) ** b
        for _ in range(l0):
            self._step()
    def _f(self, y):
        y = min(max(y, 1e-12), 1 - 1e-12)
        return min(max(self.k * math.tan(self.a * y) * (1 - y) ** self.b, 1e-12), 1 - 1e-12)
    def _step(self):
        f0, f1, f2 = self._f(self.x[0]), self._f(self.x[1]), self._f(self.x[2]); e = self.e
        self.x = [(1 - e) * f0 + e * (f1 + f2) / 2, (1 - e) * f1 + e * (f2 + f0) / 2, (1 - e) * f2 + e * (f0 + f1) / 2]
    def raw(self, n):
        out = np.empty((n, 3))
        for i in range(n):
            self._step(); out[i, 0], out[i, 1], out[i, 2] = self.x
        return out


class S3(Scheme):
    name = "S3"; color = True
    BASE = (1.526564542335471, 3.143892438432545, 0.274355311340238, 0.394857698348593, 0.762757068948018, 0.689837458934875)
    def digest(self, P, key):
        R, G, B = [P[..., i].ravel().astype(np.int64) for i in range(3)]
        SV = (((B + G) % 256) ^ R).astype(np.uint8)
        return hashlib.sha256(np.array(self._keys(key)).tobytes() + SV.tobytes()).digest()
    def _keys(self, key):
        kb = bytes(key); return [self.BASE[i] + (kb[i] / 255.0 - 0.5) * 1e-3 for i in range(6)]
    def state(self, key, d):
        a, b, e, x1, x2, x3 = self._keys(key); D = 40960.0
        a -= ((d[0] + d[1]) ^ (d[2] + d[3] + d[4])) / D; b += ((d[5] + d[6]) & (d[7] + d[8] + d[9])) / D
        e += ((d[10] + d[11]) ^ (d[12] + d[13] + d[14])) / D; x1 -= ((d[15] + d[16]) & (d[17] + d[18] + d[19])) / D
        x2 += ((d[20] + d[21] + d[22]) ^ (d[23] + d[24] + d[25])) / D; x3 -= ((d[26] + d[27] + d[28]) ^ (d[29] + d[30] + d[31])) / D
        return (a, b, e, x1 % 1, x2 % 1, x3 % 1)
    def chaos(self, st):
        return NCACMLSource(*st)
    def encrypt(self, P, src, dig):
        M, N, _ = P.shape; MN = M * N; c = src.chaotic
        X = src.raw(4 * MN) if c else src.raw(12 * MN).reshape(4 * MN, 3)
        Xp = (1e6 * X - np.round(1e6 * X)) if c else X - 0.5          # Eqs. (11)-(13), theta = 6
        X1, X2, X3 = Xp[:, 0], Xp[:, 1], Xp[:, 2]
        r = [int(np.fix(np.mod(abs(v) * 10 ** t, 8))) + 1 for v, t in [(X3[MN - 1], 10), (X1[M + N - 1], 9), (X2[3 * MN - 1], 11)]]
        i = np.arange(1, M + 1)
        Sd = np.mod(np.fix(np.abs(X3[M + 2 * i - 1]) * 1e12 + np.abs(X1[N + 3 * i - 1]) * 1e11 + np.abs(X2[5 * M + i * N - 1]) * 1e13), 3).astype(int)
        S = np.concatenate([X3[N - 1:2 * N - 1], X2[3 * M - 1:3 * M + N - 1], X1[M + N - 1:M + 3 * N - 1]])
        TP1 = np.argsort(S, kind="stable")
        KS = [np.argsort(Xk[a:a + MN], kind="stable").reshape(M, N) + 1 for Xk, a in [(X1, MN - 1), (X2, 2 * MN - 1), (X3, 3 * MN - 1)]]
        R1, G1, B1 = (dna_encode(P[..., ch], r[ch]) for ch in range(3))
        TM = np.empty((3 * M, 4 * N), np.int64); TM[0::3], TM[1::3], TM[2::3] = R1, G1, B1
        DM = TM[:, TP1]; R2, G2, B2 = DM[:M], DM[M:2 * M], DM[2 * M:]
        R3, G3, B3 = np.empty_like(R2), np.empty_like(G2), np.empty_like(B2)
        for k in range(M):
            if Sd[k] == 0: R3[k] = ADD(R2[k], G2[k]); G3[k] = SUB(G2[k], B2[k]); B3[k] = XOR(B2[k], R3[k])
            elif Sd[k] == 1: R3[k] = SUB(R2[k], G2[k]); G3[k] = XOR(G2[k], B2[k]); B3[k] = ADD(B2[k], R3[k])
            else: R3[k] = XOR(R2[k], G2[k]); G3[k] = ADD(G2[k], B2[k]); B3[k] = SUB(B2[k], R3[k])
        R4, G4, B4 = (dna_decode(Xd, 9 - rr) for Xd, rr in zip((R3, G3, B3), r))   # decoding rules 7 - r (1-based)
        R5 = ((R4 ^ KS[0]) + KS[1]) % 256; G5 = ((G4 ^ KS[1]) + R5) % 256; B5 = ((B4 ^ G5) + KS[2]) % 256
        return np.stack([R5, G5, B5], -1).astype(np.uint8)


# =========================================================================== S4 El Ghouate et al. (maps + Josephus + Haar DWT)
class MapTripleSource(Source):
    chaotic = True
    def __init__(self, x0):
        self.x = [x0, x0, x0]
    def raw(self, n):
        out = np.empty((n, 3)); a, s, t = self.x
        for i in range(n):
            a = 4.0 * a * (1 - a); s = math.sin(math.pi * s); t = t / 0.7 if t < 0.7 else (10.0 / 3.0) * (1 - t)
            out[i] = (a, s, t)
        self.x = [a, s, t]; return out


def haar2(X):
    a = (X[0::2, 0::2] + X[0::2, 1::2] + X[1::2, 0::2] + X[1::2, 1::2]) / 2
    h = (X[0::2, 0::2] - X[0::2, 1::2] + X[1::2, 0::2] - X[1::2, 1::2]) / 2
    v = (X[0::2, 0::2] + X[0::2, 1::2] - X[1::2, 0::2] - X[1::2, 1::2]) / 2
    d = (X[0::2, 0::2] - X[0::2, 1::2] - X[1::2, 0::2] + X[1::2, 1::2]) / 2
    return a, h, v, d


def ihaar2(a, h, v, d):
    X = np.empty((a.shape[0] * 2, a.shape[1] * 2))
    X[0::2, 0::2] = (a + h + v + d) / 2; X[0::2, 1::2] = (a - h + v - d) / 2
    X[1::2, 0::2] = (a + h - v - d) / 2; X[1::2, 1::2] = (a - h - v + d) / 2
    return X


def josephus_order(n, steps):
    pos = list(range(n)); idx = 0; order = []
    for t in range(n):
        idx = (idx + int(steps[t]) - 1) % len(pos); order.append(pos.pop(idx))
    return np.array(order)


class S4(Scheme):
    name = "S4"; color = False
    def digest(self, P, key):
        return hashlib.sha256(hashlib.md5(np.ascontiguousarray(P).tobytes()).digest() + hashlib.md5(bytes(key)[:16]).digest()).digest()
    def state(self, key, d):
        kr = 0
        for b in d[1:11]: kr ^= b
        return kr / 256.0
    def chaos(self, st):
        return MapTripleSource(st)
    def _ks(self, src, M, N):
        c = src.chaotic; n = M * N
        r = src.raw(n) if c else src.raw(3 * n).reshape(n, 3)
        k1 = np.floor(np.clip(r[:, 0], 0, 0.999999) * 256).astype(np.uint8) if c else np.floor(r[:, 0] * 256).astype(np.uint8)
        k2 = np.floor(np.clip(r[:, 1], 0, 0.999999) * 256).astype(np.uint8) if c else np.floor(r[:, 1] * 256).astype(np.uint8)
        steps = 1 + np.floor(np.clip(r[:, 2], 0, 0.999999) * 16).astype(int)
        return (k1 ^ k2).reshape(M, N), josephus_order((M // 4) * (N // 4), steps)
    def encrypt(self, P, src, dig):
        M, N = P.shape; km, order = self._ks(src, M, N)
        X = (P ^ km).astype(float); a1, h1, v1, d1 = haar2(X); a2, h2, v2, d2 = haar2(a1)
        a2p = a2.ravel()[order].reshape(a2.shape)
        return ihaar2(ihaar2(a2p, h2, v2, d2), h1, v1, d1)
    def decrypt(self, C, src, dig):
        M, N = C.shape; km, order = self._ks(src, M, N)
        a1, h1, v1, d1 = haar2(np.asarray(C, float)); a2, h2, v2, d2 = haar2(a1)
        a2o = np.empty(a2.size); a2o[order] = a2.ravel()
        X = ihaar2(ihaar2(a2o.reshape(a2.shape), h2, v2, d2), h1, v1, d1)
        return (np.round(X).astype(np.int64) ^ km).astype(np.int64)


# =========================================================================== S5 Jiang & Yan (3D-HCMCMM, multi-image)
class HCMCMMSource(Source):
    chaotic = True
    def __init__(self, x, y, z, a=0.7, b=10.0, c=1.0, transient=1000):
        self.s = [x, y, z]; self.p = (a, b, c)
        for _ in range(transient): self._step()
    def _step(self):
        x, y, z = self.s; a, b, c = self.p
        self.s = [math.fmod(1 - a * x * x + y * (1 - y * y) + x * math.sin(z), 20.0) % 20.0, math.fmod(b * x, 20.0) % 20.0, math.fmod(c * z + x, 20.0) % 20.0]
    def raw(self, n):
        out = np.empty((n, 3))
        for i in range(n):
            self._step(); out[i] = self.s
        return out


def zigzag_order(m):
    idx = sorted(((i, j) for i in range(m) for j in range(m)), key=lambda t: (t[0] + t[1], t[0] if (t[0] + t[1]) % 2 else -t[0]))
    return np.array([i * m + j for i, j in idx])


def s5_initial_values(dig384):
    hx = dig384.hex(); vals = []
    for s in range(3):
        T = [int(ch, 16) for ch in hx[32 * s:32 * s + 32]]
        MC = sum(T[i] * 10.0 ** (-i) for i in range(16))
        PF = math.fmod(sum(T[i] * (i + 1) for i in range(32)) * sum(T) * 10.0 ** (-T[31]), 1.0)
        vals.append(MC + PF)
    return tuple(vals)


class S5(Scheme):
    name = "S5"; color = True; has_plaintext_hash = False
    _kscache = {}
    def digest(self, P, key):
        return hashlib.sha384(bytes(key)).digest()          # user key string only; plaintext is not hashed
    def digest_free(self, key):
        return (bytes(key) * 2)[:48]
    def state(self, key, dig):
        return s5_initial_values(dig)
    def chaos(self, st):
        return HCMCMMSource(*st)
    def _ks(self, src, m):
        L = m * m; nA = math.ceil(L / 262144) * math.log2(L); p = int(m // nA); edge = int(round(nA)) * p
        k = max(1, math.ceil(10 * (212644 / L)))
        c = src.chaotic; need = L + k * 2 * m
        r = src.raw(need) if c else src.raw(3 * need).reshape(need, 3)
        ck = (m, c, r.shape, hashlib.sha256(np.ascontiguousarray(r).tobytes()).digest())
        if ck in S5._kscache:
            return S5._kscache[ck]
        if len(S5._kscache) > 32:
            S5._kscache.clear()
        out = []
        for ch in range(3):
            v = r[:, ch]
            mask = q8(v[:L], c).reshape(m, m)
            rule = q8(np.roll(v[:L], 7), c).reshape(m, m)           # rule matrix (bits: 1 = XOR, 0 = XNOR)
            rc = np.zeros((m, m), bool); rc[edge:, :] = True                   # region C: modular addition
            rb = np.zeros((m, m), bool); rb[:edge, edge:] = True              # region B: plain XOR
            bmask = np.where(rc | rb, mask, mask ^ (~rule & 255))  # region A: XOR on rule-1 bits, XNOR on rule-0 bits
            sw = [(np.floor(unif(v[L + 2 * m * t:L + 2 * m * t + m], c) * m).astype(int) % m,
                   np.floor(unif(v[L + 2 * m * t + m:L + 2 * m * (t + 1)], c) * m).astype(int) % m) for t in range(k)]
            out.append((rc, bmask, sw))
        S5._kscache[ck] = (out, zigzag_order(m))
        return S5._kscache[ck]
    _pcache = {}
    @classmethod
    def _perm(cls, m, sw, zz):
        key = (m, hash(b"".join(x1.tobytes() + x2.tobytes() for x1, x2 in sw)))
        if key in cls._pcache:
            return cls._pcache[key]
        if len(cls._pcache) > 200:
            cls._pcache.clear()
        perm = np.arange(m * m).reshape(m, m)
        for x1, x2 in sw:
            for i in range(m):
                perm[[i, x1[i]]] = perm[[x1[i], i]]
            for j in range(m):
                perm[:, [j, x2[j]]] = perm[:, [x2[j], j]]
            perm = perm.ravel()[zz].reshape(m, m)
        cls._pcache[key] = perm.ravel()
        return cls._pcache[key]
    def encrypt(self, P, src, dig):
        m = P.shape[0]; ks, zz = self._ks(src, m); out = np.empty_like(P)
        for ch in range(3):
            rc, bm, sw = ks[ch]; x = P[..., ch].astype(np.int64)
            v = np.where(rc, (x + bm) % 256, x ^ bm)
            out[..., ch] = v.ravel()[self._perm(m, sw, zz)].reshape(m, m)
        return out.astype(np.uint8)
    def decrypt(self, C, src, dig):
        m = C.shape[0]; ks, zz = self._ks(src, m); out = np.empty_like(C)
        for ch in range(3):
            rc, bm, sw = ks[ch]; pm = self._perm(m, sw, zz)
            v = np.empty(m * m, np.int64); v[pm] = C[..., ch].ravel(); v = v.reshape(m, m)
            out[..., ch] = np.where(rc, (v - bm) % 256, v ^ bm)
        return out.astype(np.uint8)


# =========================================================================== S6 Zou et al. (HHNN-DM + logic diffusion)
class HHNNSource(Source):
    """Heterogeneous Hopfield network with discrete memristor, Eq. (8), forward Euler with dt = 0.01 (assumption)."""
    chaotic = True
    def __init__(self, x0, y0, z0, w0, p=0.75, w22=4.0, w33=-1.0, dt=0.01, transient=500):
        self.s = np.array([x0, y0, z0, w0], float); self.prm = (p, w22, w33, dt)
        for _ in range(transient): self._step()
    def _step(self):
        x1, x2, x3, x4 = self.s; p, w22, w33, dt = self.prm
        G = math.exp(-x2 * x2 / 2); R = max(x3, 0.0); t = math.tanh(x1)
        d = (-x1 + t + p * (0.2 + math.sinh(x4)) * G - 5 * R, -x2 - 13 * t + w22 * G + 4.86 * R, -x3 + 12 * t - 5.7 * G + w33 * R, 0.45 * G - 0.1 * x4)
        self.s = self.s + dt * np.array(d)
    def raw(self, n):
        out = np.empty((n, 4))
        for i in range(n):
            self._step(); out[i] = self.s
        return out


OPS6 = {1: lambda a, b: a & b, 2: lambda a, b: a | b, 3: lambda a, b: a ^ b, 4: lambda a, b: 1 - (a ^ b),
        5: lambda a, b: 1 - (a & b), 6: lambda a, b: 1 - (a | b)}   # AND, OR, XOR, XNOR, NAND, NOR (assumption for 1..6)


def inv_op6(op, out, b):
    """Return (a, ambiguous). For AND/NAND with b = 0 and OR/NOR with b = 1 the input a is not determined."""
    if op == 3: return out ^ b, False
    if op == 4: return 1 - out ^ b, False
    if op in (1, 5):
        o = out if op == 1 else 1 - out
        return (o, False) if b == 1 else (0, True)
    o = out if op == 2 else 1 - out
    return (o, False) if b == 0 else (0, True)


def s6_initial_values(k):
    k = list(k)
    m1 = lambda a, b: math.fmod(sum(k[a:b]) * 1e-3, 1.0)
    m5 = lambda a, b: math.fmod(sum(k[a:b]) * 1e-3, 0.5)
    x0 = m1(0, 4) - m5(4, 8); y0 = math.sqrt(m1(8, 12)) - m5(12, 16)
    z0 = math.log(1 + abs(m1(16, 20) - m5(20, 24))); w0 = math.sin(math.pi * m1(24, 28)) - math.cos(math.pi * m5(28, 32))
    return (x0, y0, z0, w0)


class S6(Scheme):
    name = "S6"; color = False
    def state(self, key, dig):
        return s6_initial_values(dig)
    def chaos(self, st):
        return HHNNSource(*st)
    def _ks(self, src, MN):
        c = src.chaotic
        r = src.raw(2 * MN) if c else src.raw(8 * MN).reshape(2 * MN, 4)
        X, Y, Z, W = r[:MN, 0], r[:MN, 1], r[:MN, 2], r[:MN, 3]
        f = (lambda v: np.floor(np.mod(v * 1e8, 6)).astype(int) + 1) if c else (lambda v: np.floor(frac(v, 1e6) * 6).astype(int) + 1)
        Xs = [f(Y), f(X), f(Z), f(W), f(Y + X), f(Y + Z), f(Z + W), f(X + W)]          # X10 ... X17
        X2 = (np.floor(np.mod((r[MN:, 0] + r[MN:, 2]) * 1e8, 255)).astype(int) + 1) if c else (np.floor(frac(r[MN:, 0] + r[MN:, 2], 1e6) * 255).astype(int) + 1)
        B1 = ((X2[:, None] >> np.arange(7, -1, -1)) & 1)
        return [x.tolist() for x in Xs], B1.tolist()
    def _perm(self, M, N):
        return np.random.default_rng(12345).permutation(M * N)          # public stand-in for the key-independent X-FCSM
    def encrypt(self, P, src, dig):
        M, N = P.shape; MN = M * N; Xs, B1 = self._ks(src, MN)
        P1 = P.ravel()[self._perm(M, N)]
        Pb = ((P1[:, None] >> np.arange(7, -1, -1)) & 1).tolist()
        C = [[0] * 8 for _ in range(MN)]
        for i in range(MN):
            prev = B1[0][0] if i == 0 else C[i - 1][7]
            C[i][0] = OPS6[Xs[0][i]](Pb[i][0], prev)
            for j in range(1, 8):
                C[i][j] = OPS6[Xs[j][i]](Pb[i][j], C[i][j - 1])
        CC = [[0] * 8 for _ in range(MN)]
        for j in range(7, -1, -1):
            for i in range(MN - 1, -1, -1):
                if j == 7 and i == MN - 1:
                    CC[i][j] = OPS6[Xs[0][i]](OPS6[Xs[7][i]](C[i][j], B1[i][7]), B1[i][0])
                else:
                    nxt = CC[i + 1][j] if i + 1 < MN else CC[0][j + 1]         # Z-shaped continuation (assumption)
                    CC[i][j] = OPS6[Xs[j][i]](OPS6[Xs[7 - j][i]](C[i][j], nxt), B1[i][j])
        CCa = np.array(CC, np.uint8)
        return (np.packbits(CCa, axis=1).ravel()).reshape(M, N)
    def decrypt(self, Cimg, src, dig):
        M, N = Cimg.shape; MN = M * N; Xs, B1 = self._ks(src, MN)
        CC = np.unpackbits(Cimg.reshape(MN, 1).astype(np.uint8), axis=1).tolist()
        C = [[0] * 8 for _ in range(MN)]; amb = 0
        for j in range(8):
            for i in range(MN):
                if j == 7 and i == MN - 1:
                    t, a1 = inv_op6(Xs[0][i], CC[i][j], B1[i][0]); C[i][j], a2 = inv_op6(Xs[7][i], t, B1[i][7])
                else:
                    nxt = CC[i + 1][j] if i + 1 < MN else CC[0][j + 1]
                    t, a1 = inv_op6(Xs[j][i], CC[i][j], B1[i][j]); C[i][j], a2 = inv_op6(Xs[7 - j][i], t, nxt)
                amb += a1 or a2
        Pb = [[0] * 8 for _ in range(MN)]
        for i in range(MN):
            prev = B1[0][0] if i == 0 else C[i - 1][7]
            Pb[i][0], a = inv_op6(Xs[0][i], C[i][0], prev); amb += a
            for j in range(1, 8):
                Pb[i][j], a = inv_op6(Xs[j][i], C[i][j], C[i][j - 1]); amb += a
        P1 = np.packbits(np.array(Pb, np.uint8), axis=1).ravel()
        out = np.empty(MN, np.uint8); out[self._perm(M, N)] = P1
        return out.reshape(M, N), amb



# =========================================================================== helpers for S7-S10
import hmac, functools, operator
from . import fastmaps as FM


def sym4(P):
    """Bytes -> four 2-bit symbols, most significant first; shape (..., 4)."""
    P = np.asarray(P, np.int64)
    return np.stack([(P >> (6 - 2 * k)) & 3 for k in range(4)], -1)


def unsym4(S):
    S = np.asarray(S, np.int64)
    return (S[..., 0] << 6) | (S[..., 1] << 4) | (S[..., 2] << 2) | S[..., 3]


# =========================================================================== S7 Guesmi et al. (2016): SHA-256 + Lorenz + DNA XOR
# Table 2 of the paper, with each base written as its Rule-1 code (A=0, G=1, C=2, T=3); Table 3's DNA XOR is then integer XOR.
G_DEC = np.array([[0, 1, 2, 3], [0, 2, 1, 3], [1, 0, 3, 2], [1, 3, 0, 2], [2, 0, 3, 1], [2, 3, 0, 1], [3, 1, 2, 0], [3, 2, 1, 0]])
G_ENC = np.argsort(G_DEC, axis=1)


class LorenzSource(Source):
    chaotic = True
    def __init__(self, x, y, z, transient=1000):
        self.s = (x, y, z); self.tr = transient
    def raw(self, n):
        out = FM.lorenz(*self.s, n, transient=self.tr); self.s = tuple(out[-1]); self.tr = 0
        return out


class S7(Scheme):
    name = "S7"; color = True
    BASE = (10.15, 6.21, 20.38); RULE_ENC = 4; RULE_DEC = 5
    def digest(self, P, key):
        return hashlib.sha256(np.ascontiguousarray(P).tobytes()).digest()
    def state(self, key, dig):
        kb = bytes(key); u = [int.from_bytes(kb[6 * i:6 * i + 6], "big") / 2.0 ** 48 for i in range(3)]
        xr = lambda a, b: functools.reduce(operator.xor, dig[a:b], 0)
        return (self.BASE[0] + u[0] + xr(0, 11) / 256.0, self.BASE[1] + u[1] + xr(11, 22) / 256.0, self.BASE[2] + u[2] + xr(22, 32) / 256.0)
    def chaos(self, st):
        return LorenzSource(*st)
    def _ks(self, src, dig, L):
        r = src.raw(L) if src.chaotic else src.raw(3 * L).reshape(L, 3)
        perms = [np.argsort(r[:, c], kind="stable") for c in range(3)]
        kb = sym4(np.frombuffer(bytes(dig[:32]), np.uint8)).ravel()                 # 128 symbols of K
        mke = G_ENC[self.RULE_ENC - 1][np.resize(kb, L)]                            # K repeated and DNA-encoded (Mke)
        return perms, mke
    def encrypt(self, P, src, dig):
        H, W, _ = P.shape; L = 4 * H * W; perms, mke = self._ks(src, dig, L); out = np.empty_like(P)
        for c in range(3):
            V = G_ENC[self.RULE_ENC - 1][sym4(P[..., c]).ravel()] ^ mke             # steps 3-5: encode, DNA XOR
            V = V[perms[c]]                                                         # steps 6-8: V'(i) = V(l(i))
            out[..., c] = unsym4(G_DEC[self.RULE_DEC - 1][V].reshape(H, W, 4))       # steps 9-10: decode
        return out
    def decrypt(self, C, src, dig):
        H, W, _ = C.shape; L = 4 * H * W; perms, mke = self._ks(src, dig, L); out = np.empty_like(C)
        for c in range(3):
            V2 = G_ENC[self.RULE_DEC - 1][sym4(C[..., c]).ravel()]; V = np.empty_like(V2); V[perms[c]] = V2
            out[..., c] = unsym4(G_DEC[self.RULE_ENC - 1][V ^ mke].reshape(H, W, 4))
        return out


# =========================================================================== S8 Alfarajat et al. (2026): HMAC-SHA-256 + coupled map + Z4 chains
A_RULES = ["ACGT", "AGCT", "TCGA", "TGCA", "CATG", "GATC", "CTAG", "GTAC"]
A_ENC = np.array([["ACGT".index(r[b]) for b in range(4)] for r in A_RULES])     # rule, 2-bit value -> base value (A0 C1 G2 T3)
A_DEC = np.argsort(A_ENC, axis=1)
S8_NONCE = hashlib.sha256(b"HDAT-S8-fixed-nonce").digest()[:16]                  # fixed nonce, as in the paper's sensitivity protocol


class AlfarajatSource(Source):
    """Per round, the first parameter set whose orbit passes the reference code's degeneracy guard."""
    chaotic = True
    def __init__(self, rounds):
        self.rounds = list(rounds); self.i = 0
    def raw(self, n):
        cands = self.rounds[self.i % len(self.rounds)]; self.i += 1
        for c, (x, y, th, n0) in enumerate(cands):
            a = FM.alfarajat(x, y, th, n0, n)
            if not S8._degenerate(a) or c >= 16:
                return a
        return a


class S8(Scheme):
    name = "S8"; color = True; ROUNDS = 2; EPS = 1e-6
    def digest(self, P, key):
        return hashlib.sha256(np.ascontiguousarray(P).tobytes()).digest()
    @staticmethod
    def _degenerate(a):
        """Degeneracy guard of the authors' reference code (dnachaos.py, v6): reseed when the orbit collapses."""
        if np.unique(a).size < a.size // 2:
            return True
        N = a.size // 2; m = np.floor(a[N:] * 1e15).astype(np.int64)
        for arr, nlev, crit in ((m % 256, 256, 400.0), ((m // 256) % 8, 8, 40.0), ((m // 2048) % 8, 8, 40.0)):
            h = np.bincount(arr, minlength=nlev).astype(float); e = arr.size / nlev
            if float(((h - e) ** 2 / e).sum()) > crit:
                return True
        return False
    def state(self, key, dig):
        kenc = hmac.new(bytes(key)[:32], b"ENC-KEY", hashlib.sha256).digest(); out = []
        for r in range(self.ROUNDS):
            prm = []
            for c in range(17):                      # reseed counter of the reference code (at most 16 reseeds)
                m = hmac.new(kenc, b"PARAM" + S8_NONCE + bytes(dig[:32]) + bytes([r & 0xFF, c & 0xFF]), hashlib.sha256).digest()
                g = lambda a, b: int.from_bytes(m[a:b], "big") / 2.0 ** (8 * (b - a))
                prm.append((self.EPS + (1 - 2 * self.EPS) * g(0, 8), self.EPS + (1 - 2 * self.EPS) * g(8, 16), 0.80 + 0.15 * g(16, 24), 256 + m[24]))
            out.append(prm)
        return out
    def chaos(self, st):
        return AlfarajatSource(st)
    @staticmethod
    def _round_ks(a, N):
        p = FM.fy_perm(a[:N]); Mv = np.floor(np.clip(a[N:2 * N], 0, 1) * 1e15).astype(np.int64)
        return p, Mv % 256, (Mv // 256) % 8, (Mv // 2048) % 8
    @staticmethod
    def _fwd(X, p, ks, re, rd):
        N = X.size; Xp = X[p]
        sig = (A_ENC[re[:, None], sym4(Xp)] + A_ENC[re[:, None], sym4(ks)]) % 4
        f = np.cumsum(sig.ravel()) % 4                                               # forward chain
        z = np.cumsum(f[::-1])[::-1] % 4                                             # backward chain
        return unsym4(A_DEC[rd[:, None], z.reshape(N, 4)])
    @staticmethod
    def _inv(Y, p, ks, re, rd):
        N = Y.size; z = A_ENC[rd[:, None], sym4(Y)].ravel()
        f = (z - np.append(z[1:], 0)) % 4; sig = (f - np.concatenate([[0], f[:-1]])) % 4
        e = (sig.reshape(N, 4) - A_ENC[re[:, None], sym4(ks)]) % 4
        X = np.empty(N, np.int64); X[p] = unsym4(A_DEC[re[:, None], e]); return X
    def encrypt(self, P, src, dig):
        X = np.asarray(P, np.int64).ravel(); N = X.size
        for _ in range(self.ROUNDS):
            X = self._fwd(X, *self._round_ks(src.raw(2 * N), N))
        return X.reshape(P.shape).astype(np.uint8)
    def decrypt(self, C, src, dig):
        Y = np.asarray(C, np.int64).ravel(); N = Y.size
        ks = [self._round_ks(src.raw(2 * N), N) for _ in range(self.ROUNDS)]
        for k in reversed(ks):
            Y = self._inv(Y, *k)
        return Y.reshape(C.shape).astype(np.uint8)


# =========================================================================== S9 Taqi (2026): SHA-512 key image + 2D map + chained diffusion
class TaqiSource(Source):
    chaotic = True
    def __init__(self, x, y):
        self.x, self.y = x, y
    def raw(self, n):
        out = FM.taqi(self.x, self.y, n); self.x, self.y = out[-1]; return out


def _first_unique(v, n):
    _, idx = np.unique(v, return_index=True); order = v[np.sort(idx)]
    missing = np.setdiff1d(np.arange(n), order)
    return np.concatenate([order, missing]).astype(np.int64), int(missing.size)


class S9(Scheme):
    name = "S9"; color = False; has_plaintext_hash = False
    def digest(self, P, key):          # the plain image is never hashed; SHA-512 makes the key image from the key
        return bytes(32)
    def digest_free(self, key):
        return bytes(32)
    def state(self, key, dig):
        k = bytes(key)[:64]
        x0 = (sum(k[0:20]) / 2.0 ** 20) % 1.0; x1 = (sum(k[20:44]) / 2.0 ** 24) % 1.0; x2 = (sum(k[44:64]) / 2.0 ** 20) % 1.0
        return (x0, (x0 + x1 + x2) % 1.0)
    def chaos(self, st):
        return TaqiSource(*st)
    @staticmethod
    def key_image(key, n):
        d = bytes(key)[:64]; buf = []
        while len(buf) * 64 < n:
            d = hashlib.sha512(d).digest(); buf.append(d)
        return np.frombuffer(b"".join(buf), np.uint8)[:n].astype(np.int64)
    def positions(self, src, H, W):
        cap = 64 * max(H, W)
        if src.chaotic:
            r = src.raw(cap); xs = np.floor(np.mod(r[:, 0] * 1e19, H)); ys = np.floor(np.mod(r[:, 1] * 1e16, W))
        else:
            r = src.raw(2 * cap).reshape(cap, 2); xs = np.floor(r[:, 0] * H); ys = np.floor(r[:, 1] * W)
        xs = np.clip(np.nan_to_num(xs), 0, H - 1).astype(np.int64); ys = np.clip(np.nan_to_num(ys), 0, W - 1).astype(np.int64)
        xn, fx = _first_unique(xs, H); yn, fy = _first_unique(ys, W); self.last_fallback = (fx, fy)
        return xn, yn
    def encrypt(self, P, src, dig):
        H, W = P.shape; xn, yn = self.positions(src, H, W)
        s = (np.asarray(P, np.int64)[xn][:, yn].ravel() ^ self.key_image(self._key, H * W)).tolist()
        L = len(s); ct = [0] * L; c = [0] * L; ct[0] = c[0] = s[0]
        for i in range(1, L):
            ct[i] = (s[i] + c[i - 1]) % 256; c[i] = (ct[i] + ct[i - 1]) % 256
        return np.array(c, np.uint8).reshape(H, W)
    def decrypt(self, C, src, dig):
        H, W = C.shape; xn, yn = self.positions(src, H, W); c = np.asarray(C, np.int64).ravel().tolist(); L = len(c)
        ct = [0] * L; s = [0] * L; ct[0] = s[0] = c[0]
        for i in range(1, L):
            ct[i] = (c[i] - ct[i - 1]) % 256; s[i] = (ct[i] - c[i - 1]) % 256
        sh = (np.array(s, np.int64) ^ self.key_image(self._key, L)).reshape(H, W)
        out = np.empty_like(sh); out[np.ix_(xn, yn)] = sh
        return out.astype(np.uint8)


# =========================================================================== S10 Sun, Wang and Zhao (2026): SHA-512 + 6D system + DNA + XOR chain
D8_DEC = np.array([_RULE_BITS[r] for r in range(1, 9)]); D8_ENC = np.argsort(D8_DEC, axis=1)
_CYC = [(0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 2, 3, 1), (0, 3, 1, 2), (0, 3, 2, 1)]
COMP = np.zeros((6, 4), np.int64)
for _i, _c in enumerate(_CYC):
    for _t in range(4):
        COMP[_i, _c[_t]] = _c[(_t + 1) % 4]
COMP_INV = np.argsort(COMP, axis=1)


class SunSource(Source):
    chaotic = True
    def __init__(self, s0, transient=600):
        self.s = list(s0); self.tr = transient
    def raw(self, n):
        out = FM.sun6d(self.s, n, transient=self.tr); self.s = list(out[-1]); self.tr = 0; return out


class S10(Scheme):
    name = "S10"; color = False
    def digest(self, P, key):
        return hashlib.sha512(np.ascontiguousarray(P).tobytes()).digest()
    def digest_free(self, key):
        return bytes(key)[:64]
    @staticmethod
    def sk(key):
        kb = bytes(key); return [int.from_bytes(kb[6 * j:6 * j + 6], "big") / 2.0 ** 48 for j in range(6)]
    def state(self, key, dig):
        w = list(bytes(dig)[:64]); sk = self.sk(key); wv = [sum(w[9 * i:9 * i + 9]) % 256 for i in range(6)]
        x = [wv[0] / 255.0 + sum(w[54:64]) / (10 * 255.0) + sk[0]]
        for j in range(1, 6):
            x.append(wv[j] / 255.0 + x[j - 1] + sk[j])
        return x
    def chaos(self, st):
        return SunSource(st)
    def _ks(self, src, L4):
        if src.chaotic:
            r = np.abs(src.raw(L4)); fr = lambda v, s: np.floor(np.mod(v * s, 1.0) * 1e12).astype(np.int64)
            z1 = fr(r[:, 0], 100.0) % L4; z2 = np.floor(np.mod(r[:, 1] * 1e12, 8)).astype(np.int64) + 1
            z3 = np.floor(np.mod(r[:, 2] * 1e15, 4)).astype(np.int64); z4 = np.floor(np.mod(r[:, 3] * 1e15, 6)).astype(np.int64) + 1
            z5 = np.floor(np.mod(r[:, 3] * 1e12, 3)).astype(np.int64) + 1; z6 = np.floor(np.mod(r[:, 4] * 1e15, 8)).astype(np.int64) + 1
            z7 = np.floor(np.mod(r[:, 5] * 1e15, 256)).astype(np.int64)
        else:
            u = src.raw(7 * L4).reshape(L4, 7); q = lambda c, m: np.floor(u[:, c] * m).astype(np.int64)
            z1, z2, z3, z4, z5, z6, z7 = q(0, L4), q(1, 8) + 1, q(2, 4), q(3, 6) + 1, q(4, 3) + 1, q(5, 8) + 1, q(6, 256)
        return z1, z2, z3, z4, z5, z6, z7
    @staticmethod
    def _dna(A, z2, z3, z4, z5, z6):
        b = COMP[z4 - 1, D8_ENC[z2 - 1, A]]
        b = np.where(z5 == 1, (b + z3) % 4, np.where(z5 == 2, (b - z3) % 4, b ^ z3))
        return D8_DEC[z6 - 1, b]
    @staticmethod
    def _undna(B, z2, z3, z4, z5, z6):
        b = D8_ENC[z6 - 1, B]
        b = np.where(z5 == 1, (b - z3) % 4, np.where(z5 == 2, (b + z3) % 4, b ^ z3))
        return D8_DEC[z2 - 1, COMP_INV[z4 - 1, b]]
    def _consts(self, dig):
        return sum(bytes(dig)[:64]) % 256, sum(int(math.floor(s * 1e15)) for s in self.sk(self._key)) % 256
    def encrypt(self, P, src, dig):
        M, N = P.shape; MN = M * N; L4 = 4 * MN; z1, z2, z3, z4, z5, z6, z7 = self._ks(src, L4)
        A = sym4(P).reshape(M, 4 * N).ravel()[FM.swap_perm(z1)]                           # swap permutation on the M x 4N array
        K = unsym4(self._dna(A, z2, z3, z4, z5, z6).reshape(MN, 4)).tolist()
        SW, Sk = self._consts(dig); SP = int(np.asarray(P, np.int64).sum()) % 256; z = z7[:MN].tolist()
        C = [0] * MN; C[0] = K[0] ^ SP ^ SW ^ z[0]; C[1] = K[1] ^ Sk ^ C[0] ^ z[1]
        for l in range(2, MN):
            C[l] = K[l] ^ C[l - 1] ^ C[l - 2] ^ z[l]
        return np.array(C, np.uint8).reshape(M, N)
    def decrypt(self, Cimg, src, dig):
        """The receiver lacks sum(P) mod 256: every candidate is tried and kept only if it reproduces the transmitted hash."""
        M, N = Cimg.shape; MN = M * N; L4 = 4 * MN; z1, z2, z3, z4, z5, z6, z7 = self._ks(src, L4); p = FM.swap_perm(z1)
        C = np.asarray(Cimg, np.int64).ravel().tolist(); z = z7[:MN].tolist(); SW, Sk = self._consts(dig)
        K = [0] * MN; K[1] = C[1] ^ Sk ^ C[0] ^ z[1]
        for l in range(2, MN):
            K[l] = C[l] ^ C[l - 1] ^ C[l - 2] ^ z[l]
        hits = []
        for sp in range(256):
            K[0] = C[0] ^ sp ^ SW ^ z[0]
            A = self._undna(sym4(np.array(K, np.int64)).ravel(), z2, z3, z4, z5, z6)
            S = np.empty(L4, np.int64); S[p] = A; P = unsym4(S.reshape(M, N, 4)).astype(np.uint8)
            if int(P.astype(np.int64).sum()) % 256 == sp and (hashlib.sha512(P.tobytes()).digest() == bytes(dig)[:64]):
                hits.append(P)
        return (hits[0] if hits else P), len(hits)




# =========================================================================== S11 Nagarad et al. (2026): SHA-256 + three PWLCMs + flips
def pwlcm(s, a, n, transient=0):
    out = np.empty(n)
    for t in range(transient + n):
        if s < a: s = s / a
        elif s < 0.5: s = (s - a) / (0.5 - a)
        elif s < 1 - a: s = (1 - a - s) / (0.5 - a)
        else: s = (1 - s) / a
        if t >= transient: out[t - transient] = s
    return out


class PWLCM3Source(Source):
    """Three PWLCM instances; successive raw() calls read PWLCM-1, PWLCM-2 and PWLCM-3 in turn."""
    chaotic = True
    def __init__(self, params):
        self.p = list(params); self.i = 0
    def raw(self, n):
        s, a = self.p[self.i % 3]; self.i += 1
        return pwlcm(s, a, n)


class S11(Scheme):
    name = "S11"; color = False
    def digest(self, P, key):
        return hashlib.sha256(np.ascontiguousarray(P).tobytes()).hexdigest().encode()
    def digest_free(self, key):
        return hashlib.sha256(b"free" + bytes(key)).hexdigest().encode()          # a key-derived constant digest
    @staticmethod
    def base(key):
        kb = bytes(key); u = [int.from_bytes(kb[6 * i:6 * i + 6], "big") / 2.0 ** 48 for i in range(6)]
        return [(0.1 + 0.8 * u[0], 0.05 + 0.4 * u[1]), (0.1 + 0.8 * u[2], 0.05 + 0.4 * u[3]), (0.1 + 0.8 * u[4], 0.05 + 0.4 * u[5])]
    def state(self, key, dig):
        eta = list(bytes(dig)[:64]); g = lambda i: (sum(eta[10 * i:10 * i + 10]) % 10 ** 5) / 10 ** 7      # character codes of the hex digest
        b = self.base(key)
        return [(b[0][0] + g(0), b[0][1] + g(1)), (b[1][0] + g(2), b[1][1] + g(3)), (b[2][0] + g(4), b[2][1] + g(5))], sum(eta) % 2
    def chaos(self, st):
        return PWLCM3Source(st[0])
    def _ks(self, src, M, N):
        x = src.raw(M); y = src.raw(M * N); z = src.raw(N); c = src.chaotic
        xi = np.argsort(x, kind="stable"); zi = np.argsort(z, kind="stable")
        k = (np.mod(np.ceil(1e6 * y), 256) if c else np.floor(y * 256)).astype(np.int64)
        return xi, k.reshape((M, N), order="F"), zi
    def encrypt(self, P, src, dig):
        M, N = P.shape; xi, K, zi = self._ks(src, M, N); flag = self.state(self._key, dig)[1]
        I1 = np.fliplr(P) if flag == 1 else np.flipud(P)
        I4 = ((I1[xi, :].astype(np.int64) ^ K)[:, zi])
        return (np.flipud(I4) if flag == 1 else np.fliplr(I4)).astype(np.uint8)
    def decrypt(self, C, src, dig):
        M, N = C.shape; xi, K, zi = self._ks(src, M, N); flag = self.state(self._key, dig)[1]
        I4 = np.flipud(C) if flag == 1 else np.fliplr(C)
        I3 = np.empty_like(I4); I3[:, zi] = I4; I2 = I3.astype(np.int64) ^ K; I1 = np.empty_like(I2); I1[xi, :] = I2
        return (np.fliplr(I1) if flag == 1 else np.flipud(I1)).astype(np.uint8)


# =========================================================================== S12 Arioua et al. (2026): SHA-256 + HMAC + mask statistics + 5D system + DNA
AR_RULES = ["ACGT", "AGCT", "TCGA", "TGCA", "CATG", "CTAG", "GATC", "GTAC"]       # Table 3 (00, 01, 10, 11 -> base)
AR_IDX = {"A": 0, "T": 1, "C": 2, "G": 3}                                            # Table 4 DNA XOR = integer XOR in this order
AR_ENC = np.array([[AR_IDX[r[b]] for b in range(4)] for r in AR_RULES]); AR_DEC = np.argsort(AR_ENC, axis=1)
AR_COMP = np.array([1, 0, 3, 2])                                                     # complement A<->T, C<->G


def zigzag_rect(H, W):
    idx = sorted(((i, j) for i in range(H) for j in range(W)), key=lambda t: (t[0] + t[1], t[0] if (t[0] + t[1]) % 2 else -t[0]))
    return np.array([i * W + j for i, j in idx])


class Arioua5DSource(Source):
    chaotic = True
    def __init__(self, s0):
        self.s = list(s0); self.tr = 1000
    def raw(self, n):
        with np.errstate(all="ignore"):
            out = FM.arioua5d(self.s, n, transient=self.tr)
        self.s = list(out[-1]); self.tr = 0; return out


class S12(Scheme):
    name = "S12"; color = False
    @staticmethod
    def stats(P):
        """Stand-in for the U-Net mask: Otsu threshold; statistics normalised as in the authors' supplementary check."""
        x = np.asarray(P, float).ravel(); hist = np.bincount(x.astype(int), minlength=256) / x.size; w = np.cumsum(hist); mu = np.cumsum(hist * np.arange(256))
        with np.errstate(all="ignore"):
            sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
        t = int(np.nanargmax(sb)); m = x[x > t] if (x > t).sum() >= 2 else x
        sd = m.std() if m.std() > 0 else 1.0
        kx = m.sum() / (255.0 * m.size); ky = 1 / (1 + math.exp(-float(((m - m.mean()) ** 3).mean() / sd ** 3)))
        kw = 1 / (1 + math.exp(-float(((m - m.mean()) ** 4).mean() / sd ** 4 - 3))); kz = (kx + ky) / 2
        return np.array([kx, ky, kz, kw])
    def digest(self, P, key):
        d = hashlib.sha256(np.ascontiguousarray(P).tobytes()).digest()
        return hmac.new(bytes(key)[:32], d, hashlib.sha256).digest() + self.stats(P).tobytes()
    def digest_free(self, key):
        return hmac.new(bytes(key)[:32], bytes(32), hashlib.sha256).digest() + np.array([0.5, 0.5, 0.5, 0.5]).tobytes()
    def state(self, key, dig):
        dig = bytes(dig); Hp = [int.from_bytes(dig[8 * i:8 * i + 8], "big") / (2 ** 64 - 1) for i in range(4)]; K = np.frombuffer(dig[32:64], np.float64)
        return [math.tanh(K[0] * Hp[0]), math.tanh(K[1] * Hp[1]), math.tanh(K[2] * Hp[2]), math.tanh(K[3] * Hp[3]),
                math.tanh((K[2] + K[3]) * (Hp[0] + Hp[3]) / 2)]
    def chaos(self, st):
        return Arioua5DSource(st)
    def _ks(self, src, L):
        if src.chaotic:
            r = src.raw(L)
            with np.errstate(all="ignore"):
                q = lambda v, m: np.mod(np.floor(np.nan_to_num(1e8 * np.abs(v), posinf=0.0)), m).astype(np.int64)
                return np.argsort(r[:, 0], kind="stable"), q(r[:, 2], 8), q(r[:, 3], 2), q(r[:, 4], 4)
        u = src.raw(4 * L).reshape(L, 4)
        return np.argsort(u[:, 0], kind="stable"), np.floor(u[:, 1] * 8).astype(np.int64), np.floor(u[:, 2] * 2).astype(np.int64), np.floor(u[:, 3] * 4).astype(np.int64)
    def encrypt(self, P, src, dig):
        H, W = P.shape; L = H * W; perm, R, F, Kd = self._ks(src, L)
        x = np.asarray(P, np.int64).ravel()[zigzag_rect(H, W)][perm]
        E = AR_ENC[R[:, None], sym4(x)]; E = np.where(F[:, None] == 1, AR_COMP[E], E)
        return unsym4(AR_DEC[R[:, None], E ^ Kd[:, None]]).reshape(H, W).astype(np.uint8)
    def decrypt(self, C, src, dig):
        H, W = C.shape; L = H * W; perm, R, F, Kd = self._ks(src, L)
        E = AR_ENC[R[:, None], sym4(np.asarray(C, np.int64).ravel())] ^ Kd[:, None]; E = np.where(F[:, None] == 1, AR_COMP[E], E)
        x = unsym4(AR_DEC[R[:, None], E]); y = np.empty(L, np.int64); y[perm] = x; out = np.empty(L, np.int64); out[zigzag_rect(H, W)] = y
        return out.reshape(H, W).astype(np.uint8)


# =========================================================================== S13 Mahalakshmi and Nagarajan (2026): SMLIE
S13_SALT = b"HDAT-S13-salt"; S13_T = b"2026-01-01T00:00:00"


def arnold(X, t):
    n = X.shape[0]; i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    for _ in range(t):
        Y = np.empty_like(X); Y[(i + j) % n, (i + 2 * j) % n] = X; X = Y
    return X


def arnold_inv(X, t):
    n = X.shape[0]; i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    for _ in range(t):
        X = X[(i + j) % n, (i + 2 * j) % n]
    return X


def arnold_inplace_literal(X, t):
    """Algorithm 1, lines 4-10, read literally: S(x', y') = S(x, y) inside the loop over the same array."""
    S = X.copy(); n = S.shape[0]
    for _ in range(t):
        for x in range(n):
            for y in range(n):
                S[(x + y) % n, (x + 2 * y) % n] = S[x, y]
    return S


class SMLIESource(Source):
    """Logistic sequence (first call) and Henon sequence (second call)."""
    chaotic = True
    def __init__(self, st):
        self.st = st; self.i = 0
    def raw(self, n):
        x0, r, a, b, x1, y1, _ = self.st; self.i += 1
        out = np.empty(n)
        if self.i % 2 == 1:
            x = x0; out[0] = x
            for k in range(1, n):
                x = r * x * (1 - x); out[k] = x
        else:
            x, y = x1, y1
            for k in range(n):
                x, y = 1 - a * x * x + y, b * x; out[k] = x
        return out


class S13(Scheme):
    name = "S13"; color = False
    def digest(self, P, key):
        iid = hashlib.sha1(np.ascontiguousarray(P).tobytes()).hexdigest().encode()
        return hashlib.sha512(bytes(key)[:32] + S13_SALT + S13_T + iid).digest() + hashlib.sha256(S13_T + iid).digest()
    def digest_free(self, key):
        return hashlib.sha512(bytes(key)[:32] + S13_SALT + S13_T).digest() + hashlib.sha256(S13_T).digest()
    def state(self, key, dig):
        hx = bytes(dig)[:64].hex(); v = [int(hx[8 * i:8 * i + 8], 16) / 2.0 ** 32 for i in range(16)]
        return (0.1 + 0.8 * v[0], 3.57 + 0.43 * v[1], 1.2 + 0.3 * v[2], 0.2 + 0.1 * v[3], 0.5 * v[4], 0.2 * v[5], 1 + int(10 * v[6]))
    def chaos(self, st):
        return SMLIESource(st)
    def _ks(self, src, dig, M, N):
        L = M * N; c = src.chaotic; lg = src.raw(L); he = src.raw(L)
        Lp = (np.round(lg * 255) if c else np.floor(lg * 256)).astype(np.int64).reshape((M, N), order="F") & 255
        if c:
            he = np.nan_to_num(he); he = np.round((he - he.min()) / max(he.max() - he.min(), 1e-300) * 255).astype(np.int64)
        else:
            he = np.floor(he * 256).astype(np.int64)
        Hm = np.resize(np.frombuffer(bytes(dig)[64:96], np.uint8).astype(np.int64), L).reshape((M, N), order="F")
        rng = np.random.default_rng(int.from_bytes(bytes(dig)[:64], "big")); hi = rng.integers(150, 256, L).reshape(M, N); lo = rng.integers(0, 151, L).reshape(M, N)
        Kr = rng.permutation(M); Kc = rng.permutation(N)
        return Lp, Hm, (hi, lo), Kr, Kc, he.reshape((M, N), order="F") & 255
    printed_arnold = False            # True: the in-place Arnold update of Algorithm 1 as printed (not a permutation)
    def encrypt(self, P, src, dig):
        M, N = P.shape; Lp, Hm, (hi, lo), Kr, Kc, He = self._ks(src, dig, M, N); Ta = self.state(self._key, dig)[6]
        A = arnold_inplace_literal(np.asarray(P, np.int64), Ta) if self.printed_arnold else arnold(np.asarray(P, np.int64), Ta)
        C2 = A ^ Lp ^ Hm
        self.last_salt_branch = bool(C2.mean() > 128)             # plaintext-dependent branch (side information for decryption)
        C3 = C2 ^ (hi if self.last_salt_branch else lo)
        C4 = C3[Kr, :][:, Kc]
        C5 = np.round(ihaar2(*haar2(C4.astype(float)))).astype(np.int64)            # step 6: two-level Haar DWT followed by its inverse
        C5 = np.round(ihaar2(*haar2(C5.astype(float)))).astype(np.int64)
        return (C5 ^ He).astype(np.uint8)
    def decrypt(self, E, src, dig, salt_branch=None):
        """Inverse with a separate-array Arnold map.

        salt_branch=None: the receiver does not know the plaintext-dependent salt branch; both branches are tried and the
        first one whose recomputed condition C2.mean() > 128 is consistent is returned (candidate selection, no side information).
        salt_branch=True/False: the true branch is supplied as side information.
        Returns (image, number of consistent candidates).
        """
        M, N = E.shape; Lp, Hm, (hi, lo), Kr, Kc, He = self._ks(src, dig, M, N); Ta = self.state(self._key, dig)[6]
        C4 = np.asarray(E, np.int64) ^ He; C3 = np.empty_like(C4); C3[np.ix_(Kr, Kc)] = C4
        out = []
        for salt, cond in ((hi, True), (lo, False)):
            C2 = C3 ^ salt
            if (C2.mean() > 128) == cond:
                out.append(arnold_inv(C2 ^ Lp ^ Hm, Ta).astype(np.uint8))
        if salt_branch is not None:
            return arnold_inv(C3 ^ (hi if salt_branch else lo) ^ Lp ^ Hm, Ta).astype(np.uint8), len(out)
        return (out[0] if out else arnold_inv(C3 ^ lo ^ Lp ^ Hm, Ta).astype(np.uint8)), len(out)


# =========================================================================== S14 Kareem and Pirdawood (2026): SHA-256 + deformed 3D logistic map + Gray code
class KareemSource(Source):
    chaotic = True
    def __init__(self, x, y, z, r, c):
        self.s = [x, y, z]; self.r = r; self.c = c
    def raw(self, n):
        (r1, r2, r3), (al, be, ga, de) = self.r, self.c; x, y, z = self.s; out = np.empty((n, 3))
        for i in range(n):
            x, y, z = r1 * x * x * (1 - x * x) + al * y, r2 * y * y * (1 - y * y) + be * x + de * z, r3 * z * z * (1 - z * z) + ga * x
            out[i] = (x, y, z)
        self.s = [x, y, z]; return out


class S14(Scheme):
    name = "S14"; color = True
    PUBLISHED = ((3.7, 3.72, 3.73), (0.01, 0.03, 0.02, 0.01))
    def digest(self, P, key):
        return hashlib.sha256(np.ascontiguousarray(P).tobytes()).digest()
    @staticmethod
    def params(key):
        kb = bytes(key); u = [int.from_bytes(kb[2 * i:2 * i + 2], "big") / 2.0 ** 16 for i in range(7)]
        return (3.6 + 0.3 * u[0], 3.6 + 0.3 * u[1], 3.6 + 0.3 * u[2]), (0.01 + 0.09 * u[3], 0.01 + 0.09 * u[4], 0.01 + 0.09 * u[5], 0.01 + 0.09 * u[6])
    def state(self, key, dig):
        d = bytes(dig); return (d[0] / 255.0, d[1] / 255.0, d[2] / 255.0) + self.params(key)
    def chaos(self, st):
        return KareemSource(*st)
    def _ks(self, src, L):
        if src.chaotic:
            r = src.raw(L); q = lambda v: np.mod(np.floor(np.nan_to_num(v * 1e10, posinf=0.0, neginf=0.0)), 256).astype(np.int64)
            return np.argsort(r[:, 0], kind="stable"), q(r[:, 1]) ^ q(r[:, 2])
        u = src.raw(3 * L).reshape(L, 3)
        return np.argsort(u[:, 0], kind="stable"), np.floor(u[:, 1] * 256).astype(np.int64) ^ np.floor(u[:, 2] * 256).astype(np.int64)
    def encrypt(self, P, src, dig):
        H, W, _ = P.shape; L = H * W; sig, YZ = self._ks(src, L); out = np.empty_like(P)
        for ch in range(3):
            p = np.asarray(P[..., ch], np.int64).ravel()[sig]; out[..., ch] = ((p ^ (p >> 1)) ^ YZ).reshape(H, W)
        return out
    def decrypt(self, C, src, dig):
        H, W, _ = C.shape; L = H * W; sig, YZ = self._ks(src, L); out = np.empty_like(C)
        for ch in range(3):
            g = np.asarray(C[..., ch], np.int64).ravel() ^ YZ; p = g.copy()
            for s in range(1, 8): p ^= g >> s
            q = np.empty(L, np.int64); q[sig] = p; out[..., ch] = q.reshape(H, W)
        return out


SCHEMES = {"S1": S1, "S2": S2, "S3": S3, "S4": S4, "S5": S5, "S6": S6, "S7": S7, "S8": S8, "S9": S9, "S10": S10,
           "S11": S11, "S12": S12, "S13": S13, "S14": S14}


def load_plugins(folder=None):
    """Scheme plug-ins: every plugins/*.py module that defines Scheme subclasses with a name attribute.

    A plug-in adds a scheme without any change to hdat/ or experiments/. Its transcribed publication facts
    go in plugins/<module>.facts.json and are read by hdat.evidence. Plug-ins are kept out of SCHEMES so
    that the fourteen audited schemes and their 126 certificates stay a fixed set.
    """
    import glob, importlib.util
    folder = folder or os.environ.get("HDAT_PLUGINS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plugins"))
    found = {}
    for f in sorted(glob.glob(os.path.join(folder, "*.py"))):
        spec = importlib.util.spec_from_file_location("hdat_plugin_" + os.path.splitext(os.path.basename(f))[0], f)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        for v in vars(mod).values():
            if isinstance(v, type) and issubclass(v, Scheme) and v is not Scheme and getattr(v, "name", "S?") not in ("S?", None) and v.__module__ == mod.__name__:
                found[v.name] = v
    return found


PLUGINS = load_plugins()
REGISTRY = {**SCHEMES, **PLUGINS}

ASSUMPTIONS = {
    "S1": "Image cipher of Algorithm 3 with an unspecified key schedule; keystream drawn from the RK4 pendulum reference variant seeded by the key.",
    "S2": "Eq. (4) of the original is not legible; t_i = frac(r_i + sum of four digest bytes / 1024) was used. DNA operations as Z4 arithmetic (Lemma 5).",
    "S3": "NCA map read as y' = (1 - b^-4) cot(a/(1+b)) (1+1/b)^b tan(a y)(1-y)^b (the printed Eq. (2) loses the parentheses; read literally it has a fixed point at 1); CML as Eq. (1); DNA operation tables replaced by isomorphic Z4 arithmetic; Eq. (25) typo BB2 read as B2.",
    "S4": "CKOA selection replaced by a fixed map triple (logistic, sine, tent); steps 1-16 from the tent map; orthonormal Haar DWT.",
    "S5": "Traversal and rule matrices drawn from the channel sequence; transient of 1000 iterations; single input image.",
    "S6": "Euler step 0.01; operation codes 1-6 = AND, OR, XOR, XNOR, NAND, NOR; X-FCSM replaced by a fixed public permutation; Z-shaped continuation CC(mn+1, j) = CC(1, j+1).",
    "S7": "Lorenz system integrated by classical RK4, step 0.01, 1000 transient steps (the integrator is not given); key = (x0, y0, z0) offsets at 2^-48 resolution added to the printed initial values; Rule_enc = 4 and Rule_dec = 5 for every image (the values given for Lena; the per-image entropy search of Table 5 is not repeated).",
    "S8": "Aligned with the authors' reference code (Zenodo archive v6, dnachaos.py) and checked against it bit for bit: rounds r = 0, 1 with the field bytes (r, c), degeneracy guard with reseeding, whole RGB byte array as one vector; nonce fixed per experiment; header and tag omitted (they do not touch the ciphertext body).",
    "S9": "Eq. (2) as printed (r1 = 0.98, r2 = 0.66, s1 = 0.18, s2 = 0.15), which converges to the fixed point (0, 0); k1..k64 taken as the 64 key bytes; key image from an SHA-512 chain started at the key; duplicate coordinates rejected and, when the map yields no new value within 64 max(H, W) iterations, the missing coordinates appended in ascending order; diffusion read as one forward pass with C(1) = C_temp(1).",
    "S10": "Six-dimensional system read from the preprint with delta = (10, 76, 3, 0.2, 0.1), classical RK4 with step 0.01; sk_j = 6 key bytes / 2^48; z4 and z5 both from x4 (z5 at scale 1e12); complement rules = the six 4-cycles on {A, C, G, T}; decryption recovers sum(P) mod 256 by trying all 256 values against the transmitted SHA-512.",
    "S11": "Base keys (x, p), (y, q), (z, r) from 48-bit key fields; digest characters coded by their ASCII codes as in the authors' MATLAB note; no transient (none is stated for encryption); MATLAB column-major reshape of the XOR key.",
    "S12": "U-Net mask replaced by an Otsu-threshold mask; statistics normalised as in the authors' supplementary check (sum / (255 |M|), logistic squashing of skewness and excess kurtosis, Kz as the mean of the two normalised values); rule, flip and key bases taken from floor(1e8 |s|) of the z, u and v channels; one key base per pixel; DNA flip = complement.",
    "S13": "Password = 32 key bytes, fixed salt and timestamp; Algorithm A1 (not printed) replaced by x1 = 0.5 v5, y1 = 0.2 v6, Ta = 1 + floor(10 v7); salt and row/column keys from a generator seeded by H512; Henon values min-max scaled; Arnold map applied with a separate output array (the in-place update printed in Algorithm 1 is not a permutation); DWT followed by its inverse as printed.",
    "S14": "Key (r, c) from 16-bit key fields in the published ranges; one chaotic sequence and one permutation shared by the three channels as in Algorithm 2; floor before the modulo of Eq. (3).",
}


# =========================================================================== configurations (Section 4.5)
CONFIGS = ["full", "frozen", "hashfree", "chaosfree", "hashonly", "frozen_chaosfree", "constant", "random", "counterhash"]


class _Replay(Source):
    def __init__(self, src, store, k):
        self.src, self.store, self.k, self.chaotic, self.i = src, store, k, src.chaotic, 0
    def raw(self, n):
        kk = self.k + (self.i, n); self.i += 1
        if kk not in self.store:
            self.store[kk] = self.src.raw(n)
        return self.store[kk]


_CACHE = {}


def clear_cache():
    _CACHE.clear()


def run(scheme, cfg, P, key, P_base=None):
    """Encrypt P under configuration cfg. P_base is the unperturbed plaintext used by frozen configurations."""
    scheme._key = key
    if cfg in ("full", "chaosfree", "hashonly", "random"):
        dig = scheme.digest(P, key)
    elif cfg in ("frozen", "frozen_chaosfree"):
        dig = scheme.digest(P if P_base is None else P_base, key)
    elif cfg == "hashfree":
        dig = scheme.digest_free(key)
    else:   # constant, counterhash
        dig = scheme.digest_free(bytes(64))
    if cfg in ("full", "frozen", "hashfree"):
        st = scheme.state(key, dig); src = scheme.chaos(st)
    elif cfg in ("chaosfree", "frozen_chaosfree"):
        st = scheme.state(key, dig); src = PCGSource(repr(st).encode())
    elif cfg == "hashonly":
        src = SHACounterSource(dig + bytes(key))
    elif cfg == "constant":
        st = scheme.state(bytes(64), dig); src = scheme.chaos(st)
    elif cfg == "random":
        src = URandomSource()
    elif cfg == "counterhash":
        src = SHACounterSource(b"counter")
    else:
        raise ValueError(cfg)
    if cfg not in ("random",) and isinstance(src, Source) and src.__class__ is not URandomSource:
        if len(_CACHE) > 400:
            _CACHE.clear()
        src = _Replay(src, _CACHE, (scheme.name, cfg, dig, bytes(key), P.shape))
    return scheme.encrypt(P, src, dig), src, dig
