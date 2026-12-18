"""Known-answer tests against NIST reference results (E22); data in data/nist_reference/."""
import os, sys, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import nist80022 as N
from hdat import entropy_analysis as EA
REF = os.path.join(ROOT, "data", "nist_reference")


def _bits(name):
    b = np.frombuffer(open(os.path.join(REF, "sp800_22", name), "rb").read(), np.uint8)
    return (b[(b == 48) | (b == 49)] - 48)[:1_000_000].astype(np.uint8)


def test_sp800_22_appendix_b_data_e():
    e = _bits("data.e")                       # SP 800-22 Rev. 1a, Appendix B, Example 2
    assert abs(N.frequency(e) - 0.953749) < 1e-6
    assert abs(N.block_frequency(e, 128) - 0.211072) < 1e-6
    assert abs(N.runs(e) - 0.561917) < 1e-6
    assert abs(N.universal(e) - 0.282568) < 1e-6


def test_sp800_90b_reference_mcv_markov():
    s = np.frombuffer(open(os.path.join(REF, "sp800_90b", "truerand_8bit.bin"), "rb").read(), np.uint8).astype(np.int64)
    assert abs(EA.mcv(s) - 7.8651180028995897) < 1e-4          # refdata/truerand_8bit.res
    bits = ((s[:, None] >> np.arange(7, -1, -1)) & 1).ravel()
    assert abs(EA.markov_bits(bits) - 0.99943930316686191) < 1e-9
