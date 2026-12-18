"""E24: comparison of the HDAT hash-frozen configuration with the authors' own published ablations.

E24a (S8). Alfarajat et al., Cryptography 10 (2026) 81, Table 21: 40 one-byte chosen-plaintext trials on a
256 x 256 RGB image, least significant bit flipped, nonce fixed. Published: full design NPCR 99.6104 +/- 0.0165 %;
'no content-aware seed' NPCR 100.0000 +/- 0.0000 %. The S8 re-implementation reproduces the authors' code bit for
bit (E17). Here the same protocol is applied with the digest frozen (equivalent to removing the seed for a fixed
key), on three public 256 x 256 colour images, for the LSB and, separately, for every bit plane.
E24b (all schemes). The archived E1 hash-frozen rows are split by flipped bit plane.
Usage: python experiments/published_ablation_check.py
"""
import os, sys, json
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import ciphers as C
from hdat.data import load_images
from hdat import metrics as MT
import hashlib
RES = os.path.join(ROOT, "results"); SEED = 20261224


def key_for(i):
    return hashlib.sha512(b"HDAT-key-%d" % i).digest()


def s8_protocol(n_trials=40, size=256, images=("astronaut", "coffee", "chelsea")):
    sc = C.SCHEMES["S8"](); key = key_for(0); rng = np.random.default_rng(SEED)
    imgs = [(n, P) for n, P in load_images(size, color=True) if n in images]
    rows = []
    for iname, P in imgs:
        C.clear_cache()
        c_full0, _, _ = C.run(sc, "full", P, key, P_base=P)
        for t in range(n_trials):
            Q = P.copy(); i, j, ch = int(rng.integers(0, size)), int(rng.integers(0, size)), int(rng.integers(0, 3))
            for bit in range(8):
                Q2 = P.copy(); Q2[i, j, ch] ^= np.uint8(1 << bit)
                c_fr, _, _ = C.run(sc, "frozen", Q2, key, P_base=P)
                m = MT.pair_metrics(c_full0, c_fr)
                rec = dict(image=iname, trial=t, bit=bit, config="frozen", **m)
                if bit == 0:
                    c_full1, _, _ = C.run(sc, "full", Q2, key, P_base=P)
                    rows.append(dict(image=iname, trial=t, bit=0, config="full", **MT.pair_metrics(c_full0, c_full1)))
                rows.append(rec)
        print("S8", iname, "done", flush=True)
    return pd.DataFrame(rows)


def main():
    df = s8_protocol(); df.to_csv(os.path.join(RES, "E24_s8_published_protocol.csv"), index=False)
    lsb_fr = df[(df.config == "frozen") & (df.bit == 0)]; lsb_full = df[(df.config == "full")]
    out = {"S8_published_table21": {"full_npcr_mean": 99.6104, "full_npcr_sd": 0.0165, "no_seed_npcr_mean": 100.0, "no_seed_npcr_sd": 0.0},
           "S8_reproduced_lsb": {"full_npcr_mean": 100 * lsb_full.npcr_byte.mean(), "full_npcr_sd": 100 * lsb_full.npcr_byte.std(ddof=1),
                                 "frozen_npcr_mean": 100 * lsb_fr.npcr_byte.mean(), "frozen_npcr_sd": 100 * lsb_fr.npcr_byte.std(ddof=1),
                                 "frozen_share_exactly_100": float((lsb_fr.npcr_byte == 1.0).mean()), "n": int(len(lsb_fr))},
           "S8_frozen_by_bit": df[df.config == "frozen"].groupby("bit").npcr_byte.agg(["mean", "std", "min", "max"]).mul(100).round(4).to_dict(orient="index")}
    # E24b: archived E1 frozen rows by bit plane
    rows = []
    for f in sorted(os.listdir(RES)):
        if f.startswith("E1_ablation_") and f.endswith(".csv"):
            e1 = pd.read_csv(os.path.join(RES, f), usecols=["scheme", "config", "bit", "npcr_byte", "uaci"])
            g = e1[e1.config == "frozen"].groupby(["scheme", "bit"]).agg(npcr=("npcr_byte", "mean"), n=("npcr_byte", "size")).reset_index()
            rows.append(g)
    G = pd.concat(rows); G["npcr"] *= 100; G.to_csv(os.path.join(RES, "E24_e1_frozen_by_bit.csv"), index=False)
    out["E1_frozen_by_bit_S8"] = G[G.scheme == "S8"].set_index("bit").npcr.round(4).to_dict()
    json.dump(out, open(os.path.join(RES, "E24_published_ablation.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
