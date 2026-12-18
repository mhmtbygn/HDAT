"""E23: calibration of the HDAT screening rules on a constructed reference set with design-based labels.

Two ground-truth labels are used.
  L1 (intrinsic diffusion): with every plaintext-dependent derivation fixed, a one-bit plaintext change
     is expected to produce near-global mean byte changes under the design model; this is not a universal guarantee.
     Defined only for deterministic ciphers; these are design-based reference labels, not exhaustive proofs (see L1).
  L2 (IND-CPA security): standard results for randomised modes of AES and ChaCha20 with fresh nonces or IVs;
     every deterministic encryption is not IND-CPA secure.

Rules calibrated (decision premises of hdat/kb/rules.json, evaluated by hdat/inference.py, as in the main audit):
  HDC  frozen-digest mean NPCR >= decision constant (0.995292)                  -> diffusion predicted
  LC   smallest per-size mean changed fraction (64, 128, 256) >= the constant  -> diffusion predicted
       (the smallest single-perturbation fraction is reported as a sensitivity variant)
  GDC  hash-frozen envelope DDG density >= 0.99 at 16 x 16 (bits 0 and 7, three base images)
  BAT  conventional battery: NPCR >= critical value, UACI inside the Wu interval, entropy >= 7.98 bits,
       largest |adjacent correlation| < 0.05                                   -> 'secure' predicted
  DET  repeat-encryption check: identical ciphertexts for one plaintext encrypted twice -> 'insecure'
Usage: python experiments/reference_calibration.py   (writes results/E23_*.csv|json)
"""
import os, sys, json, hashlib
import numpy as np, pandas as pd
from scipy import stats
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat.data import load_images
from hdat import metrics as MT

RES = os.path.join(ROOT, "results"); SEED = 20261223
KEY = hashlib.sha256(b"HDAT-E23-reference-key").digest(); NONCE16 = bytes(16)
WU = json.load(open(os.path.join(RES, "summary.json")))["wu_128_alpha05"]
NSTAR, ULO, UHI = WU["npcr_star"], WU["uaci_lo"], WU["uaci_hi"]


# ------------------------------------------------------------------ primitives
def _ctr(n, nonce=NONCE16, key=KEY):
    e = Cipher(algorithms.AES(key), modes.CTR(nonce)).encryptor(); return np.frombuffer(e.update(bytes(n)), np.uint8)


def _cbc(b, iv=NONCE16, key=KEY):
    pad = (-len(b)) % 16; e = Cipher(algorithms.AES(key), modes.CBC(iv)).encryptor()
    return (e.update(b + bytes(pad)) + e.finalize())[:len(b)]


def _ecb(b, key=KEY):
    e = Cipher(algorithms.AES(key), modes.ECB()).encryptor(); return e.update(b) + e.finalize()


def _sbox(seed_bytes):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "big")).permutation(256).astype(np.uint8)


def _perm(n, seed_bytes):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(seed_bytes).digest()[:8], "big")).permutation(n)


def _rev_blocks(b):
    a = np.frombuffer(b, np.uint8).reshape(-1, 16)[::-1]; return a.tobytes()


def _sbox_chain_bidir(x, S1, S2, k1, k2):
    x = x.astype(np.int64); n = x.size; c = np.empty(n, np.int64); prev = 0
    for i in range(n):
        prev = int(S1[(x[i] + prev + k1[i]) & 255]); c[i] = prev
    d = np.empty(n, np.int64); nxt = 0
    for i in range(n - 1, -1, -1):
        nxt = int(S2[(c[i] + nxt + k2[i]) & 255]); d[i] = nxt
    return d.astype(np.uint8)


def _add_chain_bidir(x, k1, k2):
    c = (np.cumsum(x.astype(np.int64) + k1) & 255)
    d = (np.cumsum((c + k2)[::-1]) & 255)[::-1]
    return d.astype(np.uint8)


def _sbox_chain_fwd(x, S1, k1):
    x = x.astype(np.int64); c = np.empty(x.size, np.int64); prev = 0
    for i in range(x.size):
        prev = int(S1[(x[i] + prev + k1[i]) & 255]); c[i] = prev
    return c.astype(np.uint8)


def _xor_fib(x, k):
    c = np.empty(x.size, np.uint8); a = b = 0
    for i in range(x.size):
        v = x[i] ^ k[i] ^ a ^ b; c[i] = v; b, a = a, v
    return c


def _logistic(n, x0=0.3141592653589793):
    x = x0; out = np.empty(n, np.uint8)
    for i in range(n):
        x = 3.99 * x * (1 - x); out[i] = int(x * 256) % 256
    return out


# ------------------------------------------------------------------ reference ciphers: f(P, digest) -> C (uint8, same shape)
def mk(f):
    return lambda P, dig: f(P.reshape(-1), dig, P.size).reshape(P.shape)


DET = {
    "D1 AES-CTR, fixed nonce": mk(lambda x, d, n: x ^ _ctr(n)),
    "D2 ChaCha20, fixed nonce": mk(lambda x, d, n: x ^ np.frombuffer(Cipher(algorithms.ChaCha20(KEY, NONCE16), mode=None).encryptor().update(bytes(n)), np.uint8)),
    "D3 AES-ECB": mk(lambda x, d, n: np.frombuffer(_ecb(x.tobytes()), np.uint8)),
    "D4 AES-CBC, fixed IV, one pass": mk(lambda x, d, n: np.frombuffer(_cbc(x.tobytes()), np.uint8)),
    "D5 AES-CBC, two passes (reversed block order)": mk(lambda x, d, n: np.frombuffer(_cbc(_rev_blocks(_cbc(x.tobytes()))), np.uint8)),
    "D6 keyed S-box chain, forward and backward": mk(lambda x, d, n: _sbox_chain_bidir(x, _sbox(KEY + b"1"), _sbox(KEY + b"2"), _ctr(n).astype(np.int64), _ctr(2 * n)[n:].astype(np.int64))),
    "D7 additive chain, forward and backward": mk(lambda x, d, n: _add_chain_bidir(x, _ctr(n).astype(np.int64), _ctr(2 * n)[n:].astype(np.int64))),
    "D8 keyed permutation and XOR": mk(lambda x, d, n: x[_perm(n, KEY)] ^ _ctr(n)),
    "D9 logistic-map XOR": mk(lambda x, d, n: x ^ _logistic(n)),
    "D10 XOR chain C_l = P_l ^ K_l ^ C_l-1 ^ C_l-2": mk(lambda x, d, n: _xor_fib(x, _ctr(n))),
    "D11 keyed S-box chain, forward only": mk(lambda x, d, n: _sbox_chain_fwd(x, _sbox(KEY + b"1"), _ctr(n).astype(np.int64))),
    "D12 AES-CBC, three passes": mk(lambda x, d, n: np.frombuffer(_cbc(_rev_blocks(_cbc(_rev_blocks(_cbc(x.tobytes()))))), np.uint8)),
    "D13 digest-keyed XOR (keyed null cipher)": mk(lambda x, d, n: x ^ _ctr(n, nonce=d[:16])),
    "D14 digest-keyed XOR, no key (keyless null cipher)": mk(lambda x, d, n: x ^ np.frombuffer(b"".join(hashlib.sha512(d + i.to_bytes(8, "big")).digest() for i in range(1, n // 64 + 2))[:n], np.uint8)),
    "D15 digest-keyed AES-CBC, one pass": mk(lambda x, d, n: np.frombuffer(_cbc(x.tobytes(), iv=d[:16]), np.uint8)),
    "D16 digest-keyed AES-CBC, two passes": mk(lambda x, d, n: np.frombuffer(_cbc(_rev_blocks(_cbc(x.tobytes(), iv=d[:16])), iv=d[16:32]), np.uint8)),
    "D17 digest-keyed permutation and XOR": mk(lambda x, d, n: x[_perm(n, KEY + d)] ^ _ctr(n, nonce=d[:16])),
    "D18 digest-keyed S-box chain, forward and backward": mk(lambda x, d, n: _sbox_chain_bidir(x, _sbox(KEY + d + b"1"), _sbox(KEY + d + b"2"), _ctr(n, nonce=d[:16]).astype(np.int64), _ctr(2 * n, nonce=d[16:32])[n:].astype(np.int64))),
    "D19 digest-keyed additive chain, forward and backward": mk(lambda x, d, n: _add_chain_bidir(x, _ctr(n, nonce=d[:16]).astype(np.int64), _ctr(2 * n, nonce=d[16:32])[n:].astype(np.int64))),
}
# L1 design-based reference classes (comment gives the analytic reason)
L1 = {
    "D1 AES-CTR, fixed nonce": 0,            # point-wise XOR: exactly one byte changes
    "D2 ChaCha20, fixed nonce": 0,           # point-wise XOR
    "D3 AES-ECB": 0,                         # block-local: 16 of 16,384 bytes
    "D4 AES-CBC, fixed IV, one pass": 0,     # suffix only: mean (L+1)/(2L) by Proposition 6
    "D5 AES-CBC, two passes (reversed block order)": 1,   # the reversed second pass starts from a changed block
    "D6 keyed S-box chain, forward and backward": 1,      # bijective S-boxes: every position differs except chance coincidences
    "D7 additive chain, forward and backward": 0,         # Delta d_i = (L - i) delta mod 256: half the bytes unchanged for bit 7
    "D8 keyed permutation and XOR": 0,       # point-wise after relabelling
    "D9 logistic-map XOR": 0,                # point-wise
    "D10 XOR chain C_l = P_l ^ K_l ^ C_l-1 ^ C_l-2": 0,   # Proposition 7: suffix with period-3 zeros
    "D11 keyed S-box chain, forward only": 0,              # suffix only (Proposition 6)
    "D12 AES-CBC, three passes": 1,
    "D13 digest-keyed XOR (keyed null cipher)": 0,         # frozen digest: point-wise
    "D14 digest-keyed XOR, no key (keyless null cipher)": 0,
    "D15 digest-keyed AES-CBC, one pass": 0,               # frozen digest: suffix only
    "D16 digest-keyed AES-CBC, two passes": 1,
    "D17 digest-keyed permutation and XOR": 0,
    "D18 digest-keyed S-box chain, forward and backward": 1,
    "D19 digest-keyed additive chain, forward and backward": 0,
}
RAND = {   # randomised encryptions, fresh nonce or IV per call (IND-CPA secure by standard results)
    "R1 AES-CTR, fresh nonce": lambda P: (P.reshape(-1) ^ _ctr(P.size, nonce=os.urandom(16))).reshape(P.shape),
    "R2 AES-CBC, fresh IV": lambda P: np.frombuffer(_cbc(P.tobytes(), iv=os.urandom(16)), np.uint8).reshape(P.shape),
    "R3 AES-GCM, fresh nonce": lambda P: np.frombuffer(AESGCM(KEY).encrypt(os.urandom(12), P.tobytes(), None)[:P.size], np.uint8).reshape(P.shape),
    "R4 ChaCha20, fresh nonce": lambda P: (P.reshape(-1) ^ np.frombuffer(Cipher(algorithms.ChaCha20(KEY, os.urandom(16)), mode=None).encryptor().update(bytes(P.size)), np.uint8)).reshape(P.shape),
    "R5 ChaCha20-Poly1305, fresh nonce": lambda P: np.frombuffer(ChaCha20Poly1305(KEY).encrypt(os.urandom(12), P.tobytes(), None)[:P.size], np.uint8).reshape(P.shape),
}


def digest(P):
    return hashlib.sha256(np.ascontiguousarray(P).tobytes()).digest()


def perturb(P, rng, bit=None):
    Q = P.copy(); i, j = int(rng.integers(0, P.shape[0])), int(rng.integers(0, P.shape[1])); b = int(rng.integers(0, 8)) if bit is None else bit
    Q[i, j] ^= np.uint8(1 << b); return Q, b


def battery(rows):
    df = pd.DataFrame(rows)
    return dict(npcr=df.npcr_byte.mean(), uaci=df.uaci.mean(), entropy=df.entropy.mean(), corr=df.corr_abs.max(),
                bat=bool(df.npcr_byte.mean() >= NSTAR and ULO <= df.uaci.mean() <= UHI and df.entropy.mean() >= 7.98 and df.corr_abs.max() < 0.05))


def main():
    """The HDC, LC and GDC decisions are taken by the same knowledge base and inference engine as the
    main audit (hdat/kb/rules.json, decision premises only). LC uses the same statistic as the main audit:
    the smallest per-size mean changed fraction. The smallest single-perturbation fraction is reported
    as a sensitivity variant."""
    sys.path.insert(0, ROOT)
    from hdat import inference
    kb = inference.load_kb(); certs = {c["id"]: c for c in kb["certificates"]}
    decide = lambda cid, facts: inference.evaluate(kb, certs[cid], facts, roles=("decision",))[0]
    rng = np.random.default_rng(SEED)
    imgs = load_images(128, color=False)
    rows_all, summ, sweep = [], [], []
    for nm, f in DET.items():
        full, frozen = [], []
        for iname, P in imgs:
            dP = digest(P); c0 = f(P, dP); cor = MT.adjacent_correlation(c0)
            ca = max(abs(cor["h"]), abs(cor["v"]), abs(cor["d"]))
            for j in range(2):
                Q, b = perturb(P, rng)
                m_full = MT.pair_metrics(c0, f(Q, digest(Q))); m_fr = MT.pair_metrics(c0, f(Q, dP))
                full.append(dict(entropy=MT.shannon_entropy(c0), corr_abs=ca, **m_full)); frozen.append(dict(**m_fr))
                rows_all.append(dict(cipher=nm, image=iname, pert=j, bit=b, npcr_full=m_full["npcr_byte"], uaci_full=m_full["uaci"],
                                     npcr_frozen=m_fr["npcr_byte"], uaci_frozen=m_fr["uaci"]))
        bt = battery(full); fz = pd.DataFrame(frozen)
        npcr_fr, uaci_fr = fz.npcr_byte.mean(), fz.uaci.mean()
        # size sweep 64, 128, 256 (3 images x 5 perturbations, frozen digest), every changed fraction stored
        sw = []
        for size in (64, 128, 256):
            for iname, P in load_images(size, color=False)[:3]:
                dP = digest(P); c0 = f(P, dP)
                for j in range(5):
                    Q, b = perturb(P, rng); fr = float(np.mean(MT.changed_mask(c0, f(Q, dP))))
                    sw.append(dict(cipher=nm, size=size, image=iname, pert=j, bit=b, changed_fraction=fr))
        sweep += sw; sw = pd.DataFrame(sw)
        lc_size_mean = float(sw.groupby("size").changed_fraction.mean().min()); lc_single = float(sw.changed_fraction.min())
        # GDC: envelope DDG at 16 x 16, bits 0 and 7, three base images (frozen digest)
        env = np.zeros((256, 256), bool)
        for iname, P in load_images(16, color=False)[:3]:
            dP = digest(P); c0 = f(P, dP).reshape(-1)
            for u in range(256):
                for b in (0, 7):
                    Q = P.copy(); Q.flat[u] ^= np.uint8(1 << b); env[u] |= (f(Q, dP).reshape(-1) != c0)
        gdc_density = float(env.mean())
        P0 = imgs[0][1]; det = bool(np.array_equal(f(P0, digest(P0)), f(P0, digest(P0))))
        facts = {"frozen_npcr_mean": npcr_fr, "frozen_uaci_mean": uaci_fr, "full_npcr_mean": bt["npcr"], "lc_min_size_mean": lc_size_mean,
                 "lc_sizes": "64-128-256", "beta": float("nan"), "gdc_envelope_density": gdc_density, "gdc_full_density": float("nan")}
        ab = {"Verified": "V", "Conditionally verified": "CV", "Contradicted": "C", "Insufficient evidence": "IE"}
        summ.append(dict(cipher=nm, deterministic=det, uses_digest=nm.split()[0] in ("D13", "D14", "D15", "D16", "D17", "D18", "D19"),
                         L1_intrinsic_diffusion=L1[nm], L2_indcpa_secure=0, npcr_full=bt["npcr"], uaci_full=bt["uaci"],
                         entropy=bt["entropy"], max_abs_corr=bt["corr"], battery_pass=bt["bat"], npcr_frozen=npcr_fr, uaci_frozen=uaci_fr,
                         HDC=ab[decide("HDC", facts)], LC_min_size_mean=lc_size_mean, LC=ab[decide("LC", facts)],
                         LC_min_single=lc_single, LC_single_variant="V" if lc_single >= kb["thresholds"]["T_tau_npcr"]["value"] else "C",
                         GDC_density=gdc_density, GDC=ab[decide("GDC", facts)]))
        print(nm, "done", flush=True)
    for nm, f in RAND.items():
        full = []
        for iname, P in imgs:
            c0 = f(P); cor = MT.adjacent_correlation(c0); ca = max(abs(cor["h"]), abs(cor["v"]), abs(cor["d"]))
            for j in range(2):
                Q, b = perturb(P, rng); m = MT.pair_metrics(c0, f(Q)); full.append(dict(entropy=MT.shannon_entropy(c0), corr_abs=ca, **m))
        bt = battery(full); P0 = imgs[0][1]
        summ.append(dict(cipher=nm, deterministic=bool(np.array_equal(f(P0), f(P0))), uses_digest=False, L1_intrinsic_diffusion=np.nan, L2_indcpa_secure=1,
                         npcr_full=bt["npcr"], uaci_full=bt["uaci"], entropy=bt["entropy"], max_abs_corr=bt["corr"], battery_pass=bt["bat"]))
        print(nm, "done", flush=True)
    S = pd.DataFrame(summ); S.to_csv(os.path.join(RES, "E23_reference_summary.csv"), index=False)
    pd.DataFrame(rows_all).to_csv(os.path.join(RES, "E23_reference_tests.csv"), index=False)
    pd.DataFrame(sweep).to_csv(os.path.join(RES, "E23_reference_size_sweep.csv"), index=False)

    def cm(pred, truth):
        pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
        tp, tn = int((pred & truth).sum()), int((~pred & ~truth).sum()); fp, fn = int((pred & ~truth).sum()), int((~pred & truth).sum())
        def cp(k, n):
            if n == 0: return [np.nan, np.nan]
            return [0.0 if k == 0 else float(stats.beta.ppf(0.025, k, n - k + 1)), 1.0 if k == n else float(stats.beta.ppf(0.975, k + 1, n - k))]
        return dict(TP=tp, FP=fp, TN=tn, FN=fn, sensitivity=tp / (tp + fn) if tp + fn else np.nan, sens_CI=cp(tp, tp + fn),
                    specificity=tn / (tn + fp) if tn + fp else np.nan, spec_CI=cp(tn, tn + fp), accuracy=(tp + tn) / len(pred), accuracy_CI=cp(tp + tn, len(pred)))
    D = S[S.deterministic & S.L1_intrinsic_diffusion.notna()]; Dd = D[D.uses_digest]
    out = {"wu": WU, "rule_source": "hdat/kb/rules.json (decision premises), version " + kb["version"],
           "n_deterministic": int(len(D)), "n_randomised": int((~S.deterministic).sum()),
           "HDC_vs_L1": cm(D.HDC.isin(["V", "CV"]), D.L1_intrinsic_diffusion == 1),
           "HDC_vs_L1_digest_keyed_only": cm(Dd.HDC.isin(["V", "CV"]), Dd.L1_intrinsic_diffusion == 1),
           "LC_vs_L1": cm(D.LC == "V", D.L1_intrinsic_diffusion == 1),
           "LC_single_perturbation_variant_vs_L1": cm(D.LC_single_variant == "V", D.L1_intrinsic_diffusion == 1),
           "GDC_vs_L1": cm(D.GDC == "V", D.L1_intrinsic_diffusion == 1),
           "BATTERY_vs_L2": cm(S.battery_pass, S.L2_indcpa_secure == 1),
           "DETERMINISM_vs_L2": cm(~S.deterministic, S.L2_indcpa_secure == 1),
           "BATTERY_vs_L1": cm(D.battery_pass, D.L1_intrinsic_diffusion == 1)}
    json.dump(out, open(os.path.join(RES, "E23_calibration.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
