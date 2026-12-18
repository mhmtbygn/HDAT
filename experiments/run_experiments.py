"""HDAT experiments E1-E14. Usage: python experiments/run_experiments.py E1 [E2 ...] [--schemes S1,S2]"""
import sys, os, json, time, tracemalloc, hashlib, argparse, math
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import ciphers as C
from hdat.data import load_images
from hdat import metrics as MT
from hdat import entropy_analysis as EA
from hdat import nist80022 as NI
from hdat import graph_analysis as GA
from hdat import mathematical_audit as MA
from hdat import reversibility as RV
from hdat import controls as CT

WORK = os.environ.get("HDAT_WORKDIR", ROOT)            # output root; held-out plug-in runs use a separate folder
RES = os.path.join(WORK, "results"); os.makedirs(RES, exist_ok=True)
SEED = 20261217


def key_for(i):
    return hashlib.sha512(b"HDAT-key-%d" % i).digest()


def perturb(P, rng, with_channel=False):
    Q = P.copy(); idx = tuple(int(rng.integers(0, s)) for s in P.shape[:2]); ch = int(rng.integers(0, P.shape[2])) if P.ndim == 3 else None
    b = int(rng.integers(0, 8)); loc = idx + ((ch,) if ch is not None else ())
    Q[loc] ^= np.uint8(1 << b)
    return (Q, b, idx, (-1 if ch is None else ch)) if with_channel else (Q, b, idx)


def images_for(scheme, size):
    return load_images(size, color=scheme.color)


# ------------------------------------------------------------------ E1 ablation factorial (matched perturbations)
def E1(schemes, n_keys=2, n_pert=2, size=128):
    """Every configuration receives the same (image, key, row, column, channel, bit) perturbations.

    The perturbations are drawn once per scheme before the configuration loop, so configuration
    contrasts are paired at the level of the individual one-bit change.
    """
    rows = []
    for nm in schemes:
        sc = C.REGISTRY[nm](); imgs = images_for(sc, size); rng = np.random.default_rng(SEED + int(nm[1:]))
        plan = {}
        for ii, (iname, P) in enumerate(imgs):
            for k in range(n_keys):
                for j in range(n_pert):
                    plan[(ii, k, j)] = perturb(P, rng, with_channel=True)
        for cfg in C.CONFIGS:
            C.clear_cache()
            for ii, (iname, P) in enumerate(imgs):
                for k in range(n_keys):
                    key = key_for(k)
                    t0 = time.perf_counter(); c0, _, _ = C.run(sc, cfg, P, key, P_base=P); t_enc = time.perf_counter() - t0
                    ent = MT.shannon_entropy(c0); cor = MT.adjacent_correlation(c0)
                    for j in range(n_pert):
                        Q, b, idx, ch = plan[(ii, k, j)]
                        c1, _, _ = C.run(sc, cfg, Q, key, P_base=P)
                        m = MT.pair_metrics(c0, c1)
                        rows.append(dict(scheme=nm, config=cfg, image=iname, key=k, pert=j, bit=b, row=idx[0], col=idx[1], channel=ch, time_s=t_enc,
                                         entropy=ent, corr_h=cor["h"], corr_v=cor["v"], corr_d=cor["d"], **m))
            print(nm, cfg, "done", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(RES, f"E1_ablation_{'_'.join(schemes)}.csv"), index=False)
    return rows


# ------------------------------------------------------------------ E2 perturbation study (5 seeds x 20 perturbations)
def E2(schemes, size=128):
    rows = []
    for nm in schemes:
        sc = C.REGISTRY[nm](); P = images_for(sc, size)[0 if sc.color else 1][1]; key = key_for(0)
        for cfg in ["full", "frozen"]:
            C.clear_cache(); c0, _, _ = C.run(sc, cfg, P, key, P_base=P)
            for seed in range(5):
                rng = np.random.default_rng(1000 + seed)
                for j in range(20):
                    Q, b, idx = perturb(P, rng); c1, _, _ = C.run(sc, cfg, Q, key, P_base=P)
                    rows.append(dict(scheme=nm, config=cfg, seed=seed, pert=j, bit=b, row=idx[0], col=idx[1], **MT.pair_metrics(c0, c1)))
        print(nm, "E2 done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f"E2_perturbations_{'_'.join(schemes)}.csv"), index=False)


# ------------------------------------------------------------------ E3 key sensitivity (30 keys)
# number of leading key bytes that each re-implemented key schedule actually reads (0: the scheme has no user key)
KEY_BYTES = {"S1": 32, "S2": 6, "S3": 6, "S4": 16, "S5": 64, "S6": 0, "S7": 18, "S8": 32, "S9": 64, "S10": 36, "S11": 36, "S12": 32, "S13": 32, "S14": 14}


def E3(schemes, size=128, n_keys=30):
    rows = []
    for nm in schemes:
        if KEY_BYTES[nm] == 0:
            print(nm, "E3 skipped: no user key in the published key schedule", flush=True); continue
        sc = C.REGISTRY[nm](); P = images_for(sc, size)[0 if sc.color else 1][1]; rng = np.random.default_rng(77)
        for k in range(n_keys):
            key = key_for(100 + k); kb = bytearray(key); pos = int(rng.integers(0, KEY_BYTES[nm])); bit = int(rng.integers(0, 8)); kb[pos] ^= 1 << bit
            C.clear_cache(); c0, _, _ = C.run(sc, "full", P, key); c1, _, _ = C.run(sc, "full", P, bytes(kb))
            rows.append(dict(scheme=nm, key=k, byte=pos, bit=bit, **MT.pair_metrics(c0, c1)))
        print(nm, "E3 done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f"E3_keysens_{'_'.join(schemes)}.csv"), index=False)


# ------------------------------------------------------------------ E4 size sweep with the hash frozen
def E4(schemes):
    rows = []
    for nm in schemes:
        sc = C.REGISTRY[nm](); sizes = [64, 128, 256] if nm in ("S1", "S6") else [64, 128, 256, 512, 1024]
        for size in sizes:
            imgs = images_for(sc, size)[:3]; rng = np.random.default_rng(5)
            for iname, P in imgs:
                C.clear_cache(); key = key_for(0); t0 = time.perf_counter(); c0, _, _ = C.run(sc, "frozen", P, key, P_base=P); t = time.perf_counter() - t0
                for j in range(5):
                    Q, b, idx = perturb(P, rng); c1, _, _ = C.run(sc, "frozen", Q, key, P_base=P)
                    ch = MT.changed_mask(c0, c1)
                    rows.append(dict(scheme=nm, size=size, image=iname, pert=j, bit=b, changed_bytes=int(ch.sum()), units=int(ch.size), time_s=t,
                                     **MT.pair_metrics(c0, c1)))
            print(nm, size, "E4 done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f"E4_sizes_{'_'.join(schemes)}.csv"), index=False)


# ------------------------------------------------------------------ E5 differential dependency graphs
def E5(schemes, size=16, R=3):
    out = {}
    for nm in schemes:
        sc = C.REGISTRY[nm](); imgs = images_for(sc, size); key = key_for(0); res = {}
        bases = [imgs[i][1] for i in (0, 1, 4)][:R]
        for cfg in ["frozen", "full"]:
            C.clear_cache(); Ps = bases if cfg == "frozen" else bases[:1]; env = None; fun = None
            for P in Ps:
                enc = (lambda X, P=P: C.run(sc, cfg, X, key, P_base=P)[0])
                A = GA.functional_ddg(enc, P)
                fun = A if fun is None else fun; env = A if env is None else (env | A)
            res[cfg] = {"functional": GA.graph_metrics(fun), "envelope": GA.graph_metrics(env)}
            np.save(os.path.join(RES, f"E5_ddg_{nm}_{cfg}_envelope.npy"), env)
        out[nm] = res; print(nm, "E5 done", flush=True)
        json.dump({nm: res}, open(os.path.join(RES, f"E5_ddg_{nm}.json"), "w"), indent=1)


# ------------------------------------------------------------------ E6 control ciphers
def E6(size=128):
    imgs = load_images(size, True); rng = np.random.default_rng(9); rows = []
    for nm, f in CT.CONTROLS.items():
        for iname, P in imgs:
            c0 = f(P); ent = MT.shannon_entropy(c0); cor = MT.adjacent_correlation(c0)
            for j in range(2):
                Q, b, idx = perturb(P, rng); c1 = f(Q)
                rows.append(dict(control=nm, image=iname, pert=j, bit=b, entropy=ent, corr_h=cor["h"], corr_v=cor["v"], **MT.pair_metrics(c0, c1)))
        print(nm, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "E6_controls.csv"), index=False)


# ------------------------------------------------------------------ E7 NIST SP 800-22, 30 sequences per stream
def E7(n_seq=30, n_bits=2 ** 18):
    need = n_seq * n_bits
    coords, _, _ = EA.camera_stream(n_pos=200, seed=31)
    bits = lambda a: np.unpackbits(np.asarray(a, np.uint8))
    frames = coords  # coordinate stream in frame order
    streams = {
        "Camera: 11-bit coordinates": ((coords[:, None] >> np.arange(10, -1, -1)) & 1).ravel(),
        "Camera: coordinates mod 256": bits(coords % 256),
        "Camera: least significant bit": (coords & 1).astype(np.uint8),
        "Camera: sign of change": (np.diff(coords.reshape(-1, 2), axis=0).ravel() > 0).astype(np.uint8),
    }
    blk = []
    i = 0; ctr = 0
    while len(blk) * 512 < need:
        chunk = coords[i:i + 80]; blk.append(hashlib.sha512(chunk.astype(">i4").tobytes() + ctr.to_bytes(8, "big")).digest()); i += 80; ctr += 1
    streams["Camera: SHA-512 conditioned"] = bits(np.frombuffer(b"".join(blk), np.uint8))
    for algo in ("sha256", "sha512"):
        h = getattr(hashlib, algo); out = []; c = 0
        while len(out) * h().digest_size * 8 < need:
            out.append(h(b"counter" + c.to_bytes(8, "big")).digest()); c += 1
        streams[f"{algo.upper()[:3]}-{algo[3:]} counter"] = bits(np.frombuffer(b"".join(out), np.uint8))
    streams["OS CSPRNG"] = bits(np.frombuffer(os.urandom(need // 8 + 1), np.uint8))
    streams["PCG64"] = bits(np.random.default_rng(1).integers(0, 256, need // 8 + 1, dtype=np.uint8))
    x = 0.3141592653589793; lb = np.empty(need, np.uint8)
    for t in range(need):
        x = 3.99 * x * (1 - x); lb[t] = x > 0.5
    streams["Logistic map (threshold)"] = lb
    res = {}
    for nm, s in streams.items():
        m = min(n_seq, s.size // n_bits)
        if m == 0:
            res[nm] = {"sequences": 0}; continue
        seqs = [s[t * n_bits:(t + 1) * n_bits].astype(np.uint8) for t in range(m)]
        r = NI.evaluate_streams(seqs, return_pvalues=True); r["_sequences"] = m; r["_tests_passed"] = int(sum(v.get("passed", False) for k, v in r.items() if isinstance(v, dict)))
        r["_tests_applicable"] = int(sum(1 for k, v in r.items() if isinstance(v, dict) and v.get("applicable", 0) > 0)); res[nm] = r
        print(nm, m, r["_tests_passed"], "/", r["_tests_applicable"], flush=True)
    json.dump(res, open(os.path.join(RES, "E7_nist_multiseq.json"), "w"), indent=1, default=float)


# ------------------------------------------------------------------ E8 entropy source: estimators, sensitivity, IID screen
def E8():
    out = {}
    base, nR, nG = EA.camera_stream(n_pos=8, seed=11)
    out["baseline_counts"] = {"red": nR, "green": nG, "coords": int(base.size)}
    sym = (base % 256)[:200000]
    out["baseline_estimates_mod256"] = EA.estimate_symbols(sym)
    out["baseline_marginal_mcv_raw_coords"] = EA.mcv(base)
    out["baseline_diff_mcv"] = EA.mcv(np.diff(base.reshape(-1, 2), axis=0).ravel())
    out["iid_screen"] = EA.iid_screen(sym[:50000], n_perm=200)
    sens = []
    variants = [("baseline", {}), ("noise 0.03", {"noise": 0.03}), ("noise 0.12", {"noise": 0.12}), ("marker x0.75", {"r_scale": 0.75}),
                ("marker x1.5", {"r_scale": 1.5}), ("30 fps", {"fps": 30}), ("120 fps", {"fps": 120}), ("exposure 1/60 s", {"exposure": 1 / 60}),
                ("exposure 1/250 s", {"exposure": 1 / 250})]
    for nm, kw in variants:
        s, r, g = EA.camera_stream(n_pos=8, seed=11, **kw); sy = (s % 256)[:150000]
        e = EA.estimate_symbols(sy, fast=True)
        sens.append(dict(variant=nm, coords=int(s.size), red=r, green=g, mcv_marginal_raw=EA.mcv(s), **{f"est_{k}": v for k, v in e.items()},
                         budget_bits=float(e["min"] * s.size)))
        print(nm, flush=True)
    pd.DataFrame(sens).to_csv(os.path.join(RES, "E8_camera_sensitivity.csv"), index=False)
    json.dump(out, open(os.path.join(RES, "E8_entropy.json"), "w"), indent=1, default=float)


# ------------------------------------------------------------------ E9 effective key retention
def E9():
    s3p, s3t = MA.ekr_s3(); s6p, s6t = MA.ekr_s6()
    out = {"S3": {"per_parameter": s3p, "total": s3t}, "S4": MA.ekr_s4(), "S5": MA.ekr_s5(), "S6": {"per_value": s6p, "total": s6t},
           "S7": MA.ekr_s7(), "S9": MA.ekr_s9(), "S10": MA.ekr_s10(), "S11": MA.ekr_s11(), "S14": MA.ekr_s14(),
           "lemma2_couplings": MA.uaci_coupling_checks()}
    P = load_images(128, False)[1][1]; out["lemma4_permutation_only_counterexample"] = MA.lemma4_counterexample(P)
    json.dump(out, open(os.path.join(RES, "E9_ekr.json"), "w"), indent=1, default=float)


# ------------------------------------------------------------------ E10 reversibility
def E10(schemes=None, size=64):
    """Round trips for every scheme whose decryption is re-implemented (decrypt is not None).

    S13 is decrypted under three conditions: the Arnold step as printed (in place), the corrected
    separate-array Arnold step without side information (candidate selection), and the corrected step with
    the true plaintext-dependent salt branch supplied as side information.
    """
    out = {"catalogue": RV.operation_catalogue(), "rounding": RV.rounding_counterexample()}
    rt = []
    for nm, cls in (C.SCHEMES if schemes is None else {k: C.REGISTRY[k] for k in schemes}).items():
        if cls.decrypt is None:
            continue
        sc = cls(); imgs = images_for(sc, size)
        conds = ["as_described"] if nm != "S13" else ["printed_in_place_arnold", "corrected_no_side_information", "corrected_true_side_information"]
        for cond in conds:
            if nm == "S13":
                sc.printed_arnold = (cond == "printed_in_place_arnold")
            for iname, P in imgs:
                key = key_for(0); C.clear_cache(); c, src, dig = C.run(sc, "full", P, key)
                src2 = sc.chaos(sc.state(key, dig))
                if cond == "corrected_true_side_information":
                    r = sc.decrypt(np.asarray(c), src2, dig, salt_branch=sc.last_salt_branch)
                else:
                    r = sc.decrypt(np.asarray(c), src2, dig)
                amb = None
                if isinstance(r, tuple): r, amb = r
                row = dict(scheme=nm, condition=cond, image=iname, exact=bool(np.array_equal(np.asarray(r).astype(np.int64), P.astype(np.int64))),
                           pixel_error_rate=float(np.mean(np.asarray(r).astype(np.int64) != P.astype(np.int64))), ambiguous_bits=amb)
                if nm == "S4":
                    c8 = np.clip(np.round(c), 0, 255)
                    r8 = sc.decrypt(c8, sc.chaos(sc.state(key, dig)), dig)
                    row.update(out_of_range=float(np.mean((c < 0) | (c > 255))), noninteger=float(np.mean(np.abs(c - np.round(c)) > 1e-9)),
                               exact_after_8bit=bool(np.array_equal(r8, P.astype(np.int64))), error_rate_after_8bit=float(np.mean(r8 != P.astype(np.int64))))
                rt.append(row)
            if nm == "S13":
                sc.printed_arnold = False
        print(nm, "E10 done", flush=True)
    pd.DataFrame(rt).to_csv(os.path.join(RES, "E10_roundtrip.csv"), index=False)
    # explicit S6 collision on an 8 x 8 image with the hash frozen
    sc = C.SCHEMES["S6"](); P = images_for(sc, 8)[1][1]; key = key_for(0); C.clear_cache(); c0, _, _ = C.run(sc, "frozen", P, key, P_base=P)
    coll = None
    for u in range(P.size):
        for b in range(8):
            Q = P.copy().reshape(-1); Q[u] ^= np.uint8(1 << b); Q = Q.reshape(P.shape)
            if np.array_equal(C.run(sc, "frozen", Q, key, P_base=P)[0], c0):
                coll = {"pixel": u, "bit": b, "P_value": int(P.flat[u]), "Q_value": int(Q.flat[u])}; break
        if coll: break
    out["S6_collision_8x8"] = coll
    json.dump(out, open(os.path.join(RES, "E10_reversibility.json"), "w"), indent=1, default=str)


# ------------------------------------------------------------------ runtime and memory
def E11(size=128):
    rows = []
    for nm, cls in C.SCHEMES.items():
        sc = cls(); P = images_for(sc, size)[0][1]; key = key_for(0)
        for rep in range(3):
            C.clear_cache(); tracemalloc.start(); t0 = time.perf_counter(); C.run(sc, "full", P, key); t = time.perf_counter() - t0
            cur, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
            rows.append(dict(scheme=nm, rep=rep, time_s=t, peak_mem_MB=peak / 2 ** 20, size=size))
    pd.DataFrame(rows).to_csv(os.path.join(RES, "E11_runtime.csv"), index=False)


# ------------------------------------------------------------------ E12 chosen-plaintext attack on S5 (no plaintext hash)
def E12(sizes=(64, 128, 256, 512)):
    out = []
    for m in sizes:
        sc = C.SCHEMES["S5"](); key = key_for(0); C.clear_cache()
        enc = lambda X: np.asarray(C.run(sc, "full", X, key)[0])
        L = m * m; nb = int(np.ceil(np.log2(L))); idx = np.arange(L)
        c0 = enc(np.zeros((m, m, 3), np.uint8)); bitc = []
        for b in range(nb):
            X = np.where(((idx >> b) & 1).reshape(m, m, 1) == 1, 255, 0).astype(np.uint8).repeat(3, 2)
            bitc.append(enc(X))
        Pt = load_images(m, True)[3][1]; Ct = enc(Pt); rec = np.zeros_like(Pt)
        for ch in range(3):
            z = c0[..., ch].ravel().astype(np.int64); code = np.zeros(L, np.int64); isadd = np.zeros(L, bool)
            for b, cb in enumerate(bitc):
                v = cb[..., ch].ravel().astype(np.int64); ch_ = v != z; code[ch_] |= (1 << b)
                isadd |= ch_ & (v == (z + 255) % 256) & (v != (255 - z))
            src_of = np.empty(L, np.int64); src_of[:] = code             # ciphertext position q came from plaintext index code[q]
            ct = Ct[..., ch].ravel().astype(np.int64)
            val = np.where(isadd, (ct - z) % 256, ct ^ z)
            r = np.zeros(L, np.int64); r[src_of] = val; rec[..., ch] = r.reshape(m, m)
        frac = float(np.mean(rec == Pt))
        out.append({"size": m, "L": L, "chosen_plaintexts": 1 + nb, "recovered_fraction": frac, "bound_1_plus_ceil_log2_L": 1 + nb})
        print(m, 1 + nb, frac, flush=True)
    json.dump(out, open(os.path.join(RES, "E12_s5_cpa.json"), "w"), indent=1)


# ------------------------------------------------------------------ E13 synchronisation of the S3 lattice sites
def E13(n=200):
    sc = C.SCHEMES["S3"](); key = key_for(0); rows = []
    for t in range(n):
        d = hashlib.sha256(b"E13-%d" % t).digest(); st = sc.state(key, d); r = C.NCACMLSource(*st).raw(2000)
        rows.append(dict(trial=t, d13=float(np.abs(r[:, 0] - r[:, 2]).max()), d12=float(np.abs(r[:, 0] - r[:, 1]).max()),
                         d23=float(np.abs(r[:, 1] - r[:, 2]).max())))
    df = pd.DataFrame(rows); df["any_pair_synchronised"] = (df[["d12", "d13", "d23"]].min(axis=1) < 1e-12)
    r = C.NCACMLSource(*C.S3.BASE).raw(2000)
    out = {"n": n, "any_pair_synchronised": int(df.any_pair_synchronised.sum()), "x1_x2": int((df.d12 < 1e-12).sum()),
           "x1_x3": int((df.d13 < 1e-12).sum()), "x2_x3": int((df.d23 < 1e-12).sum()),
           "published_parameters": {"d12": float(np.abs(r[:, 0] - r[:, 1]).max()), "d13": float(np.abs(r[:, 0] - r[:, 2]).max()),
                                    "d23": float(np.abs(r[:, 1] - r[:, 2]).max())}}
    df.to_csv(os.path.join(RES, "E13_s3_sync.csv"), index=False); json.dump(out, open(os.path.join(RES, "E13_s3_sync.json"), "w"), indent=1)
    print(out, flush=True)


# ------------------------------------------------------------------ E14 mechanisms of S7-S10 and their published statistics
def E14():
    from hdat import statistical_analysis as SA
    out = {}
    # S9: the printed map has a stable fixed point at the origin; how many coordinates still come from it at each size
    sc = C.SCHEMES["S9"](); x0, y0 = 2.2888e-4, 3.7730e-4
    tr = C.FM.taqi(x0, y0, 6000); r1, r2 = 0.98, 0.66
    out["S9_map"] = {"jacobian_at_origin": [r1, r2], "spectral_radius": max(r1, r2), "x_after": {str(n): float(tr[n - 1, 0]) for n in (100, 1000, 3000, 6000)},
                     "y_after": {str(n): float(tr[n - 1, 1]) for n in (100, 1000, 3000, 6000)},
                     "first_step_x1e19_below_1": int(np.argmax(tr[:, 0] * 1e19 < 1)), "first_step_y1e16_below_1": int(np.argmax(tr[:, 1] * 1e16 < 1))}
    fb = []
    for m in (64, 128, 256, 512, 1024, 2048):
        for k in range(5):
            key = key_for(k); src = sc.chaos(sc.state(key, bytes(32))); sc.positions(src, m, m)
            fb.append(dict(size=m, key=k, rows_fallback=sc.last_fallback[0], cols_fallback=sc.last_fallback[1]))
        src = C.TaqiSource(x0, y0); sc.positions(src, m, m)
        fb.append(dict(size=m, key="published x0, y0", rows_fallback=sc.last_fallback[0], cols_fallback=sc.last_fallback[1]))
    pd.DataFrame(fb).to_csv(os.path.join(RES, "E14_s9_fallback.csv"), index=False)
    # S9: NPCR against the position of the changed pixel in the diffusion order (suffix propagation, Proposition 6)
    P = load_images(128, False)[1][1]; key = key_for(0); C.clear_cache(); c0, _, _ = C.run(sc, "full", P, key)
    src = sc.chaos(sc.state(key, bytes(32))); xn, yn = sc.positions(src, 128, 128)
    rowpos = np.empty(128, int); rowpos[xn] = np.arange(128); colpos = np.empty(128, int); colpos[yn] = np.arange(128)
    rng = np.random.default_rng(14); rows = []
    for t in range(400):
        i, j, b = int(rng.integers(0, 128)), int(rng.integers(0, 128)), int(rng.integers(0, 8))
        Q = P.copy(); Q[i, j] ^= np.uint8(1 << b); c1, _, _ = C.run(sc, "full", Q, key)
        q = rowpos[i] * 128 + colpos[j]; rows.append(dict(trial=t, bit=b, order_index=int(q), bound=(128 * 128 - q) / (128 * 128), **MT.pair_metrics(c0, c1)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "E14_s9_suffix.csv"), index=False)
    out["S9_suffix"] = {"n": len(df), "max_excess_over_bound": float((df.npcr_byte - df.bound).max()), "corr_npcr_bound": float(np.corrcoef(df.npcr_byte, df.bound)[0, 1]),
                        "mean_npcr": float(df.npcr_byte.mean()), "share_above_wu": float((df.npcr_byte >= SA.wu_critical(128, 128)[0]).mean())}
    # S10: with the hash frozen the XOR chain repeats the difference with period three (Proposition 7)
    sc = C.SCHEMES["S10"](); P = load_images(128, False)[1][1]; C.clear_cache(); c0, _, _ = C.run(sc, "frozen", P, key, P_base=P); rows = []
    for t in range(200):
        Q = P.copy(); i, j, b = int(rng.integers(0, 128)), int(rng.integers(0, 128)), int(rng.integers(0, 8)); Q[i, j] ^= np.uint8(1 << b)
        c1, _, _ = C.run(sc, "frozen", Q, key, P_base=P); d = (c0.astype(np.int64) ^ c1.astype(np.int64)).ravel()
        per3 = bool(np.all(d[2:] == (d[1:-1] ^ d[:-2])) )
        rows.append(dict(trial=t, bit=b, npcr=float(np.mean(d != 0)), fibonacci_xor_everywhere=per3,
                    fibonacci_xor_share=float(np.mean(d[2:] == (d[1:-1] ^ d[:-2]))), distinct_differences=int(np.unique(d[d != 0]).size)))
    df = pd.DataFrame(rows); df.to_csv(os.path.join(RES, "E14_s10_chain.csv"), index=False)
    out["S10_chain"] = {"n": len(df), "npcr_min": float(df.npcr.min()), "npcr_mean": float(df.npcr.mean()), "npcr_max": float(df.npcr.max()),
                        "fibonacci_share_min": float(df.fibonacci_xor_share.min()), "distinct_differences_max": int(df.distinct_differences.max())}
    # published statistics against Wu et al.'s critical values
    w256 = SA.wu_critical(256, 256); w512 = SA.wu_critical(512, 512); w2048 = SA.wu_critical(2048, 2048)
    g = {"Lena": ([99.5926, 99.6216, 99.6323], [33.3386, 33.3595, 33.1250]), "Peppers": ([99.6216, 99.6307, 99.6017], [34.2633, 34.0188, 34.1718]),
         "Baboon": ([99.5956, 99.6017, 99.5712], [33.7037, 33.9495, 33.8044])}
    gr = []
    for im, (np_, ua) in g.items():
        for ch, a, u in zip("RGB", np_, ua):
            gr.append(dict(image=im, channel=ch, npcr=a, uaci=u, npcr_pass=a / 100 >= w256[0], uaci_pass=w256[1][0] <= u / 100 <= w256[1][1]))
    out["S7_published"] = {"wu_256": w256, "rows": gr, "uaci_fail": int(sum(not r["uaci_pass"] for r in gr)), "npcr_fail": int(sum(not r["npcr_pass"] for r in gr))}
    out["S9_published"] = {"wu_2048": w2048, "npcr": 99.86, "uaci": 39.31, "npcr_pass": 0.9986 >= w2048[0], "uaci_pass": w2048[1][0] <= 0.3931 <= w2048[1][1],
                           "npcr_z": SA.wu_z(2048, 2048, 0.9986, "npcr"), "uaci_z": SA.wu_z(2048, 2048, 0.3931, "uaci")}
    out["S8_published"] = {"wu_512": w512, "npcr_key": 99.6092, "uaci_key": 33.4865, "npcr_pass": 0.996092 >= w512[0], "uaci_pass": w512[1][0] <= 0.334865 <= w512[1][1]}
    json.dump(out, open(os.path.join(RES, "E14_new_schemes.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "S7_published"}, default=float)[:2000], flush=True)


# ------------------------------------------------------------------ E15 chosen-plaintext attack on S9 (no plaintext hash, keyless diffusion)
def E15(sizes=(64, 128, 256, 512)):
    out = []
    for m in sizes:
        sc = C.SCHEMES["S9"](); key = key_for(0); C.clear_cache()
        enc = lambda X: np.asarray(C.run(sc, "full", X, key)[0]).astype(np.int64)
        def strip(c):                                  # the diffusion is invertible without the key: recover ShG xor K
            c = c.ravel().tolist(); L = len(c); ct = [0] * L; s = [0] * L; ct[0] = s[0] = c[0]
            for i in range(1, L):
                ct[i] = (c[i] - ct[i - 1]) % 256; s[i] = (ct[i] - c[i - 1]) % 256
            return np.array(s, np.int64).reshape(m, m)
        nb = int(np.ceil(np.log2(m) / 8)); used = 1
        K = strip(enc(np.zeros((m, m), np.uint8)))      # all-zero image: ShG = 0, so the stripped ciphertext is the key image
        rows = np.zeros(m, np.int64); cols = np.zeros(m, np.int64); idx = np.arange(m)
        for b in range(nb):
            Xr = np.repeat(((idx >> (8 * b)) & 255)[:, None], m, 1).astype(np.uint8); Xc = Xr.T.copy()
            rows |= (strip(enc(Xr)) ^ K)[:, 0] << (8 * b); cols |= (strip(enc(Xc)) ^ K)[0, :] << (8 * b); used += 2
        Pt = load_images(m, False)[3][1]; Sh = strip(enc(Pt)) ^ K
        rec = np.empty((m, m), np.int64); rec[np.ix_(rows, cols)] = Sh
        frac = float(np.mean(rec == Pt)); out.append({"size": m, "chosen_plaintexts": used, "recovered_fraction": frac})
        print(m, used, frac, flush=True)
    json.dump(out, open(os.path.join(RES, "E15_s9_cpa.json"), "w"), indent=1)


# ------------------------------------------------------------------ E16 hash-removal theorem: does frozen-digest NPCR depend on key or generator?
def E16(schemes, size=64, n_keys=10, n_pert=10):
    rows = []
    for nm in schemes:
        sc = C.REGISTRY[nm](); P = images_for(sc, size)[1][1]; rng = np.random.default_rng(16)
        perts = [perturb(P, rng) for _ in range(n_pert)]
        for cfg in ("frozen", "frozen_chaosfree"):
            for k in range(n_keys):
                key = key_for(200 + k); C.clear_cache(); c0 = np.asarray(C.run(sc, cfg, P, key, P_base=P)[0])
                for j, (Q, b, idx) in enumerate(perts):
                    c1 = np.asarray(C.run(sc, cfg, Q, key, P_base=P)[0]); ch = MT.changed_mask(c0, c1)
                    rows.append(dict(scheme=nm, config=cfg, key=k, pert=j, bit=b, changed=int(ch.sum()), units=int(ch.size), **MT.pair_metrics(c0, c1)))
        print(nm, "E16 done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, f"E16_invariance_{'_'.join(schemes)}.csv"), index=False)


# ------------------------------------------------------------------ E19 mechanisms and published statistics of S11-S14
def E19():
    from hdat import statistical_analysis as SA
    out = {}; key = key_for(0)
    # S12: the u component grows without bound (du/dt = d u - y z, d = 1 > 0), so the flip bits become constant
    sc = C.SCHEMES["S12"](); rows = []
    for k in range(5):
        P = load_images(256, False)[k][1]; st = sc.state(key, sc.digest(P, key))
        with np.errstate(all="ignore"):
            r = C.FM.arioua5d(st, 65536)
        u = np.abs(r[:, 3]); f = np.mod(np.floor(np.nan_to_num(1e8 * u, posinf=0.0)), 2)
        rows.append(dict(image=k, u_final=float(u[-1]), first_index_u1e8_above_2p53=int(np.argmax(1e8 * u > 2.0 ** 53)), flip_ones_first_1000=float(f[:1000].mean()),
                         flip_ones_after=float(f[int(np.argmax(1e8 * u > 2.0 ** 53)):].mean()), xyz_bounded=bool(np.isfinite(r[:, :3]).all() and np.abs(r[:, :3]).max() < 100)))
    out["S12_u"] = rows
    # S13: the in-place Arnold update of Algorithm 1 is not a permutation; logistic parameter range contains periodic windows
    lab = np.arange(64 * 64, dtype=np.int64).reshape(64, 64); lost = []          # every pixel carries its own label
    for t in (1, 2, 5):
        A = C.arnold_inplace_literal(lab, t); B = C.arnold(lab, t); surv = int(np.unique(A).size)
        lost.append(dict(iterations=t, pixels=int(lab.size), labels_surviving=surv, labels_lost=int(lab.size - surv), positions_differing_from_permutation=int((A != B).sum())))
    out["S13_arnold"] = lost
    rr = np.linspace(3.57, 4.0, 4301); lyap = []
    for r_ in rr:
        x = 0.4; acc = 0.0
        for i in range(3000):
            x = r_ * x * (1 - x)
            if i >= 1000: acc += math.log(abs(r_ * (1 - 2 * x)) + 1e-300)
        lyap.append(acc / 2000)
    lyap = np.array(lyap); out["S13_logistic"] = {"grid": int(rr.size), "share_nonpositive_lyapunov": float((lyap <= 0).mean())}
    # S14: one keystream and one permutation for the three channels; the XOR of two cipher channels is key independent up to the permutation
    sc = C.SCHEMES["S14"](); P = load_images(128, True)[0][1]; C.clear_cache(); c, src, dig = C.run(sc, "full", P, key)
    c = np.asarray(c).astype(np.int64); sig = sc._ks(sc.chaos(sc.state(key, dig)), 128 * 128)[0]
    g = lambda v: v ^ (v >> 1); pr = P[..., 0].astype(np.int64).ravel()[sig]; pg = P[..., 1].astype(np.int64).ravel()[sig]
    out["S14_channels"] = {"cR_xor_cG_equals_gray_of_pR_xor_pG_permuted": bool(np.array_equal((c[..., 0] ^ c[..., 1]).ravel(), g(pr ^ pg))),
                           "hash_bytes_used": 3}
    # S11 / S14 / S12 / S13: hash-frozen NPCR equals one unit (no diffusion stage)
    # published values
    w = lambda m: SA.wu_critical(m, m)
    t8 = [("AirplaneU2", 2048, 99.6095, 33.4500), ("Female", 2048, 99.8610, 39.3147), ("Airport", 1024, 99.6920, 36.8885), ("Man", 1024, 99.6493, 34.7860),
          ("Mandrill", 512, 99.7601, 38.0586), ("cameraman", 512, 99.6296, 34.1451), ("Boat", 512, 99.6098, 33.4669), ("Aerial", 256, 99.6094, 33.4586),
          ("Cameraman", 256, 99.7070, 35.3329), ("Couple", 256, 99.6979, 36.8697), ("House", 256, 99.6994, 34.8045), ("Pentagon", 256, 99.6948, 35.1047)]
    rows = [dict(image=a, size=m, npcr=b, uaci=u, npcr_z=SA.wu_z(m, m, b / 100, "npcr"), uaci_z=SA.wu_z(m, m, u / 100, "uaci"),
                 uaci_inside=bool(w(m)[1][0] <= u / 100 <= w(m)[1][1])) for a, m, b, u in t8]
    out["S9_table8"] = {"rows": rows, "uaci_outside": int(sum(not r["uaci_inside"] for r in rows)), "n": len(rows),
                        "npcr_above_3sd": int(sum(r["npcr_z"] > 3 for r in rows)), "p_binom": SA.binom_upper(int(sum(not r["uaci_inside"] for r in rows)), len(rows), 0.05)}
    t4 = [("1", 99.63, 37.18), ("2", 99.60, 39.79), ("3", 99.68, 33.12), ("4", 99.63, 36.49), ("5", 99.67, 43.94)]
    rows = [dict(image=a, size=225, npcr=b, uaci=u, uaci_z=SA.wu_z(225, 225, u / 100, "uaci"), uaci_inside=bool(w(225)[1][0] <= u / 100 <= w(225)[1][1])) for a, b, u in t4]
    out["S13_table4"] = {"rows": rows, "uaci_outside": int(sum(not r["uaci_inside"] for r in rows)), "n": len(rows),
                         "p_binom": SA.binom_upper(int(sum(not r["uaci_inside"] for r in rows)), len(rows), 0.05), "claimed_ideal_uaci": 43.94, "claimed_optimal_npcr": 99.67}
    json.dump(out, open(os.path.join(RES, "E19_s11_s14.json"), "w"), indent=1, default=float)
    print(json.dumps(out, default=float)[:2500], flush=True)


# ------------------------------------------------------------------ E18 counter-hash null cipher against the standard battery
def E18(sizes=(128, 256, 512)):
    """A cipher made only of the counter 1, 2, 3, ... and SHA-512 (no chaos, no permutation, no diffusion)."""
    from hdat import statistical_analysis as SA
    rows = []; ks = []
    for size in sizes:
        rng = np.random.default_rng(18 + size); nstar, (lo, hi) = SA.wu_critical(size, size)
        for color in (False, True):
            for iname, P in load_images(size, color):
                for variant, key in (("no key", b""), ("keyed", key_for(0))):
                    c0 = CT.null_cipher(P, key); cor = MT.adjacent_correlation(c0)
                    hist = np.bincount(c0.ravel(), minlength=256); e = c0.size / 256; chi2 = float(((hist - e) ** 2 / e).sum())
                    exact = bool(np.array_equal(CT.null_decrypt(c0, hashlib.sha256(np.ascontiguousarray(P).tobytes()).digest(), key), P))
                    for j in range(2):
                        Q, b, idx = perturb(P, rng); m = MT.pair_metrics(c0, CT.null_cipher(Q, key))
                        rows.append(dict(size=size, color=color, image=iname, variant=variant, pert=j, bit=b, entropy=MT.shannon_entropy(c0),
                                         corr_h=cor["h"], corr_v=cor["v"], corr_d=cor["d"], chi2=chi2, exact_decryption=exact,
                                         npcr_pass=m["npcr_byte"] >= nstar, uaci_pass=lo <= m["uaci"] <= hi, **m))
                    if variant == "keyed" and size == 128:          # key sensitivity: one key bit flipped
                        kb = bytearray(key); kb[int(rng.integers(0, 64))] ^= 1 << int(rng.integers(0, 8))
                        ks.append(dict(image=iname, color=color, **MT.pair_metrics(c0, CT.null_cipher(P, bytes(kb)))))
        print("E18", size, "done", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(RES, "E18_null_cipher.csv"), index=False)
    pd.DataFrame(ks).to_csv(os.path.join(RES, "E18_null_cipher_keysens.csv"), index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stages", nargs="+"); ap.add_argument("--schemes", default="S1,S2,S3,S4,S5,S6,S7,S8,S9,S10,S11,S12,S13,S14")
    a = ap.parse_args(); sch = a.schemes.split(","); a.schemes_given = "--schemes" in sys.argv
    for s in a.stages:
        t = time.time()
        f = globals()[s]
        f(sch) if s in ("E1", "E2", "E3", "E4", "E5", "E16") else (f(sch if a.schemes_given else None) if s == "E10" else f())
        print(s, "finished in %.1f s" % (time.time() - t), flush=True)
