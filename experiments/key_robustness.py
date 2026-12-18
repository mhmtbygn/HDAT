"""E25 key robustness: full and hash-frozen differential statistics of selected schemes under many keys.

For each scheme, K keys (derived from a fixed seed) are applied to the 30 test images at 128 x 128. Every
(image, key) pair receives one one-bit change, and the full and hash-frozen configurations receive the same
change. The output gives per-test metrics; experiments/key_robustness.py --summary aggregates them per key.
Usage: python experiments/key_robustness.py S8 [--keys 100]
       python experiments/key_robustness.py --summary
"""
import os, sys, json, hashlib, argparse
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import ciphers as C
from hdat.data import load_images
from hdat import metrics as MT

RES = os.path.join(ROOT, "results"); TAB = os.path.join(ROOT, "tables")
SEED = 20261218
TAU = 0.995292169004512          # decision constant of the knowledge base (hdat/kb/rules.json, T_tau_npcr)
SCHEMES = ["S8", "S9", "S10", "S12", "S14"]


def key_for(i):
    return hashlib.sha512(b"HDAT-robustness-key-%d" % i).digest()


def run(scheme, n_keys, size=128):
    sc = C.REGISTRY[scheme](); imgs = load_images(size, color=sc.color); rng = np.random.default_rng(SEED + int(scheme[1:]))
    rows = []
    for k in range(n_keys):
        key = key_for(k)
        for iname, P in imgs:
            Q = P.copy(); r, c = (int(rng.integers(0, s)) for s in P.shape[:2]); ch = int(rng.integers(0, P.shape[2])) if P.ndim == 3 else None
            b = int(rng.integers(0, 8)); loc = (r, c) + ((ch,) if ch is not None else ()); Q[loc] ^= np.uint8(1 << b)
            for cfg in ("full", "frozen"):
                C.clear_cache()
                c0, _, _ = C.run(sc, cfg, P, key, P_base=P); c1, _, _ = C.run(sc, cfg, Q, key, P_base=P)
                m = MT.pair_metrics(c0, c1)
                rows.append(dict(scheme=scheme, key=k, image=iname, config=cfg, bit=b, row=r, col=c, channel=-1 if ch is None else ch,
                                 npcr_byte=m["npcr_byte"], uaci=m["uaci"]))
        if (k + 1) % 10 == 0:
            print(scheme, k + 1, "keys", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f"E25_key_robustness_{scheme}.csv"), index=False)


def summary():
    cert = {(c["scheme"], c["certificate"]): c["status"] for c in json.load(open(os.path.join(RES, "certificates.json")))}
    out = []
    for sc in SCHEMES:
        f = os.path.join(RES, f"E25_key_robustness_{sc}.csv")
        if not os.path.exists(f): continue
        x = pd.read_csv(f)
        km = x.groupby(["config", "key"])[["npcr_byte", "uaci"]].mean().reset_index()
        hdc_archived = cert.get((sc, "HDC"))
        for cfg, g in km.groupby("config"):
            row = dict(scheme=sc, config=cfg, n_keys=g.key.nunique(), n_images=x.image.nunique(), npcr_mean=100 * g.npcr_byte.mean(),
                       npcr_key_sd=100 * g.npcr_byte.std(ddof=1), npcr_key_min=100 * g.npcr_byte.min(), npcr_key_max=100 * g.npcr_byte.max(),
                       uaci_mean=100 * g.uaci.mean(), uaci_key_sd=100 * g.uaci.std(ddof=1), uaci_key_min=100 * g.uaci.min(), uaci_key_max=100 * g.uaci.max())
            if cfg == "frozen":
                passes = g.npcr_byte >= TAU
                row["keys_at_or_above_tau"] = int(passes.sum())
                expected_pass = hdc_archived == "Verified"
                row["hdc_archived"] = hdc_archived
                row["keys_changing_hdc_decision"] = int((passes != expected_pass).sum())
            out.append(row)
    t = pd.DataFrame(out); t.to_csv(os.path.join(TAB, "T_E25_key_robustness.csv"), index=False)
    print(t.to_string())
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scheme", nargs="?"); ap.add_argument("--keys", type=int, default=100); ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary: summary()
    else: run(a.scheme, a.keys)
