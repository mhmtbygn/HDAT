"""Held-out scheme designs S15 and S16 (constructed for the generalisation check; not published schemes).

Both follow the hash-conditioned template h -> g -> G -> E. They are written as plug-ins: the audit code in
hdat/ and experiments/ is not changed to process them. Their expected verdicts on HDC, LC and GDC were fixed
in plugins/EXPECTED.json before any experiment was run on them.

S15  digest-keyed logistic keystream, single forward additive chain C_l = P_l + K_l + C_(l-1) (mod 256).
     A one-bit change at position l reaches only positions >= l when the digest is frozen.
S16  digest-keyed logistic keystream, keyed S-box chain run forward and then backward over the whole
     byte array. A one-bit change reaches every position when the digest is frozen.
"""
import hashlib
import numpy as np
from hdat.ciphers import Scheme, Source


class LogisticSource(Source):
    chaotic = True
    def __init__(self, x0, r, transient=200):
        self.x, self.r = float(x0), float(r)
        for _ in range(transient):
            self.x = self.r * self.x * (1.0 - self.x)
    def raw(self, n):
        out = np.empty(n); x, r = self.x, self.r
        for i in range(n):
            x = r * x * (1.0 - x); out[i] = x
        self.x = x
        return out


def _bytes(src, n):
    v = src.raw(n)
    if src.chaotic:
        return np.floor(np.mod(np.abs(v) * 1e10, 256)).astype(np.int64)
    return np.floor(v * 256).astype(np.int64) % 256


class _DigestKeyed(Scheme):
    def state(self, key, dig):
        k = bytes(key); d = bytes(dig)
        m = bytes(a ^ b for a, b in zip(k[:8], d[:8]))
        x0 = 0.05 + 0.9 * int.from_bytes(m[:7], "big") / 2.0 ** 56
        r = 3.99 + 0.0099 * int.from_bytes(k[8:12], "big") / 2.0 ** 32
        return (x0, r, d[31])
    def chaos(self, st):
        return LogisticSource(st[0], st[1])


class S15(_DigestKeyed):
    name = "S15"; color = False
    def encrypt(self, P, src, dig):
        p = np.asarray(P, np.int64).ravel(); K = _bytes(src, p.size); c = np.empty_like(p); prev = int(bytes(dig)[31])
        for l in range(p.size):
            prev = (int(p[l]) + int(K[l]) + prev) & 255; c[l] = prev
        return c.reshape(P.shape).astype(np.uint8)
    def decrypt(self, C, src, dig):
        c = np.asarray(C, np.int64).ravel(); K = _bytes(src, c.size); p = np.empty_like(c); prev = int(bytes(dig)[31])
        for l in range(c.size):
            p[l] = (int(c[l]) - int(K[l]) - prev) & 255; prev = int(c[l])
        return p.reshape(C.shape).astype(np.uint8)


class S16(_DigestKeyed):
    name = "S16"; color = True
    def _ks(self, src, L):
        sbox = np.argsort(src.raw(256), kind="stable").astype(np.int64); K1 = _bytes(src, L); K2 = _bytes(src, L)
        return sbox, np.argsort(sbox).astype(np.int64), K1, K2
    def encrypt(self, P, src, dig):
        p = np.asarray(P, np.int64).ravel(); L = p.size; S, _, K1, K2 = self._ks(src, L)
        t = np.empty_like(p); prev = int(bytes(dig)[31]); S = S.tolist()
        for l in range(L):
            prev = S[(int(p[l]) ^ int(K1[l])) + prev & 255]; t[l] = prev
        c = np.empty_like(p); prev = int(bytes(dig)[30])
        for l in range(L - 1, -1, -1):
            prev = S[(int(t[l]) ^ int(K2[l])) + prev & 255]; c[l] = prev
        return c.reshape(P.shape).astype(np.uint8)
    def decrypt(self, C, src, dig):
        c = np.asarray(C, np.int64).ravel(); L = c.size; _, Si, K1, K2 = self._ks(src, L); Si = Si.tolist()
        t = np.empty_like(c); nxt = int(bytes(dig)[30])
        for l in range(L - 1, -1, -1):
            t[l] = ((Si[int(c[l])] - nxt) & 255) ^ int(K2[l]); nxt = int(c[l])
        p = np.empty_like(c); prev = int(bytes(dig)[31])
        for l in range(L):
            p[l] = ((Si[int(t[l])] - prev) & 255) ^ int(K1[l]); prev = int(t[l])
        return p.reshape(C.shape).astype(np.uint8)
