"""Reference and control ciphers. Fixed and fresh nonce policies are separated explicitly."""
import hashlib, os
import numpy as np
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

KEY32 = bytes(range(32)); NONCE16 = bytes(16); NONCE12 = bytes(12)


def _xor(P, ks):
    return (P.reshape(-1) ^ np.frombuffer(ks[:P.size], np.uint8)).reshape(P.shape)


def aes_ctr(P, fresh):
    n = os.urandom(16) if fresh else NONCE16
    e = Cipher(algorithms.AES(KEY32), modes.CTR(n)).encryptor(); return np.frombuffer(e.update(P.tobytes()) + e.finalize(), np.uint8).reshape(P.shape)


def aes_cbc(P, fresh):
    iv = os.urandom(16) if fresh else NONCE16; data = P.tobytes(); pad = (-len(data)) % 16
    e = Cipher(algorithms.AES(KEY32), modes.CBC(iv)).encryptor(); c = e.update(data + bytes(pad)) + e.finalize()
    return np.frombuffer(c[:len(data)], np.uint8).reshape(P.shape)


def aes_gcm(P, fresh):
    n = os.urandom(12) if fresh else NONCE12
    c = AESGCM(KEY32).encrypt(n, P.tobytes(), None); return np.frombuffer(c[:P.size], np.uint8).reshape(P.shape)


def chacha20(P, fresh):
    n = os.urandom(16) if fresh else NONCE16
    e = Cipher(algorithms.ChaCha20(KEY32, n), mode=None).encryptor(); return np.frombuffer(e.update(P.tobytes()), np.uint8).reshape(P.shape)


def chacha20_poly1305(P, fresh):
    n = os.urandom(12) if fresh else NONCE12
    c = ChaCha20Poly1305(KEY32).encrypt(n, P.tobytes(), None); return np.frombuffer(c[:P.size], np.uint8).reshape(P.shape)


def sha_counter(P, algo="sha256"):
    h = getattr(hashlib, algo); out = b""; i = 0
    while len(out) < P.size:
        out += h(b"key" + i.to_bytes(8, "big")).digest(); i += 1
    return _xor(P, out)


def os_csprng(P):
    return _xor(P, os.urandom(P.size))


def pcg64(P):
    return _xor(P, np.random.default_rng(2026).integers(0, 256, P.size, dtype=np.uint8).tobytes())


def logistic(P, x0=0.3141592653589793):
    x = x0; out = np.empty(P.size, np.uint8)
    for i in range(P.size):
        x = 3.99 * x * (1 - x); out[i] = int(x * 256) % 256
    return _xor(P, out.tobytes())


def constant(P):
    return P.copy()


def fixed_permutation(P):
    return P.reshape(-1)[np.random.default_rng(7).permutation(P.size)].reshape(P.shape)


def null_cipher(P, key=b""):
    """Counter-hash null cipher: no chaos, no permutation, no diffusion. The keystream is
    SHA-512(SHA-256(P) || key || 1) || SHA-512(SHA-256(P) || key || 2) || ..., and C = P xor keystream.
    Like the audited schemes, the receiver needs the plaintext digest; with key = b"" nothing is secret."""
    d = hashlib.sha256(np.ascontiguousarray(P).tobytes()).digest(); out = []; i = 1
    while len(out) * 64 < P.size:
        out.append(hashlib.sha512(d + bytes(key) + i.to_bytes(8, "big")).digest()); i += 1
    return _xor(P, b"".join(out))


def null_decrypt(C, digest, key=b""):
    out = []; i = 1
    while len(out) * 64 < C.size:
        out.append(hashlib.sha512(digest + bytes(key) + i.to_bytes(8, "big")).digest()); i += 1
    return _xor(C, b"".join(out))


CONTROLS = {
    "AES-CTR (fixed nonce)": lambda P: aes_ctr(P, False), "AES-CTR (fresh nonce)": lambda P: aes_ctr(P, True),
    "AES-CBC (fixed IV)": lambda P: aes_cbc(P, False), "AES-CBC (fresh IV)": lambda P: aes_cbc(P, True),
    "AES-GCM (fixed nonce)": lambda P: aes_gcm(P, False), "AES-GCM (fresh nonce)": lambda P: aes_gcm(P, True),
    "ChaCha20 (fixed nonce)": lambda P: chacha20(P, False), "ChaCha20 (fresh nonce)": lambda P: chacha20(P, True),
    "ChaCha20-Poly1305 (fixed nonce)": lambda P: chacha20_poly1305(P, False), "ChaCha20-Poly1305 (fresh nonce)": lambda P: chacha20_poly1305(P, True),
    "SHA-256 counter stream": lambda P: sha_counter(P, "sha256"), "SHA-512 counter stream": lambda P: sha_counter(P, "sha512"),
    "OS CSPRNG (fresh)": os_csprng, "PCG64 (non-cryptographic, fixed seed)": pcg64, "Logistic map (fixed seed)": logistic,
    "Constant keystream": constant, "Fixed permutation": fixed_permutation,
    "Counter-hash null cipher (no key)": null_cipher, "Counter-hash null cipher (keyed)": lambda P: null_cipher(P, KEY32),
}
