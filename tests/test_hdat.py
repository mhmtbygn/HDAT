"""Unit tests for the HDAT package. Run: python -m pytest -q tests"""
import os, sys, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hdat import metrics as MT, ciphers as C, statistical_analysis as SA, mathematical_audit as MA, reversibility as RV
from hdat import nist80022 as NI, graph_analysis as GA

KEY = hashlib.sha512(b"test").digest()


def test_lemma1_constants():
    assert abs(MT.NPCR_STAR - 255 / 256) < 1e-15
    assert abs(MT.UACI_STAR - 257 / 768) < 1e-15
    assert abs(MT.UACI_MAX - 256 / 510) < 1e-15


def test_lemma2_cross_half_couplings_attain_maximum():
    r = MA.uaci_coupling_checks()
    assert r["complement"] == r["shift_half"] == r["random_cross_half"] == r["bound"] == 128.0
    assert r["random_same_half"] < 128.0


def test_uniform_pairs_match_lemma1():
    rng = np.random.default_rng(0); a = rng.integers(0, 256, 10 ** 6); b = rng.integers(0, 256, 10 ** 6)
    assert abs(MT.npcr_byte(a, b) - MT.NPCR_STAR) < 5e-4 and abs(MT.uaci(a, b) - MT.UACI_STAR) < 5e-4


def test_hdi_bounds_and_zero():
    hn, hu, h = MT.hdi(0.996, 0.996, 0.3346, 0.3346)
    assert abs(h) < 1e-12
    hn, hu, h = MT.hdi(MT.NPCR_STAR, 0.0, MT.UACI_STAR, 0.0)
    assert abs(hn - 1) < 1e-12 and abs(hu - 1) < 1e-12


def test_wu_critical_512():
    n, (lo, hi) = SA.wu_critical(512, 512, 0.05)
    assert abs(n * 100 - 99.5893) < 1e-3 and abs(lo * 100 - 33.3730) < 1e-3 and abs(hi * 100 - 33.5541) < 1e-3


def test_holm_monotone():
    adj = SA.holm([0.01, 0.04, 0.03, 0.2])
    assert np.all(adj >= np.array([0.01, 0.04, 0.03, 0.2])) and adj.max() <= 1


def test_roundtrips_exact():
    rng = np.random.default_rng(1)
    for nm in ["S1", "S4", "S5"]:
        sc = C.SCHEMES[nm](); P = rng.integers(0, 256, (32, 32, 3) if sc.color else (32, 32), dtype=np.uint8)
        C.clear_cache(); c, src, dig = C.run(sc, "full", P, KEY)
        r = sc.decrypt(np.asarray(c), sc.chaos(sc.state(KEY, dig)), dig)
        assert np.array_equal(np.asarray(r).astype(np.int64), P.astype(np.int64)), nm


def test_frozen_equals_full_on_base_image():
    sc = C.SCHEMES["S2"](); P = np.random.default_rng(2).integers(0, 256, (16, 16), dtype=np.uint8)
    C.clear_cache(); a = C.run(sc, "full", P, KEY)[0]; C.clear_cache(); b = C.run(sc, "frozen", P, KEY, P_base=P)[0]
    assert np.array_equal(a, b)


def test_rounding_collision():
    r = RV.rounding_counterexample()
    assert r["collide_after_rounding"]


def test_nist_on_fixed_pseudorandom_sample():
    # A deterministic smoke test, not a security validation.
    e = np.unpackbits(np.random.default_rng(20261217).integers(0, 256, 2 ** 17, dtype=np.uint8))
    p = NI.all_pvalues(e)
    flat = [v for vs in p.values() if vs is not None for v in vs]
    assert np.mean(np.array(flat) >= 0.01) > 0.95


def test_graph_metrics_complete_graph():
    A = np.ones((6, 6), bool); g = GA.graph_metrics(A)
    assert g["density"] == 1.0 and g["diameter_largest_scc"] == 1 and g["largest_scc"] == 6


def _img(color, m=32):
    rng = np.random.default_rng(5); shape = (m, m, 3) if color else (m, m)
    return rng.integers(0, 256, shape).astype(np.uint8)


def test_roundtrip_new_schemes():
    for nm in ["S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14"]:
        sc = C.SCHEMES[nm](); P = _img(sc.color); C.clear_cache(); c, src, dig = C.run(sc, "full", P, KEY)
        r = sc.decrypt(np.asarray(c), sc.chaos(sc.state(KEY, dig)), dig)
        r = r[0] if isinstance(r, tuple) else r
        assert np.array_equal(np.asarray(r).astype(int), P.astype(int)), nm


def test_c_maps_equal_python_twins():
    from hdat import fastmaps as FM
    assert np.array_equal(FM.lorenz(10.2, 6.3, 20.4, 200, transient=10), FM.lorenz(10.2, 6.3, 20.4, 200, transient=10, force_python=True))
    assert np.array_equal(FM.sun6d([1, 2, 3, 4, 5, 6], 200, transient=10), FM.sun6d([1, 2, 3, 4, 5, 6], 200, transient=10, force_python=True))
    assert np.array_equal(FM.arioua5d([.1, .2, .3, .1, .1], 200, transient=10), FM.arioua5d([.1, .2, .3, .1, .1], 200, transient=10, force_python=True))
    a = np.random.default_rng(0).random(500); assert np.array_equal(FM.fy_perm(a), FM.fy_perm(a, force_python=True))


def test_theorem4_pointwise_invariance():
    """Hash frozen: in a point-wise scheme the number of changed bytes does not depend on the key or the generator."""
    for nm in ["S7", "S11", "S14"]:
        sc = C.SCHEMES[nm](); P = _img(sc.color); Q = P.copy(); Q.flat[17] ^= 4; counts = set()
        for k in range(3):
            key = hashlib.sha512(b"k%d" % k).digest()
            for cfg in ("frozen", "frozen_chaosfree"):
                C.clear_cache(); a = np.asarray(C.run(sc, cfg, P, key, P_base=P)[0]); b = np.asarray(C.run(sc, cfg, Q, key, P_base=P)[0])
                counts.add(int((a != b).sum()))
        assert counts == {1}, (nm, counts)


def test_null_cipher_roundtrip_and_sensitivity():
    from hdat import controls as CT
    P = _img(False, 128); c = CT.null_cipher(P); Q = P.copy(); Q[0, 0] ^= 1
    assert np.array_equal(CT.null_decrypt(c, hashlib.sha256(P.tobytes()).digest()), P)
    assert MT.npcr_byte(c, CT.null_cipher(Q)) > 0.99


def test_s9_map_converges_to_origin():
    from hdat import fastmaps as FM
    tr = FM.taqi(5100 / 2 ** 20, 0.0109, 3000)
    assert tr[-1, 0] < 1e-20 and tr[-1, 1] < 1e-20
