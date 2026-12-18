"""E22: known-answer validation of the HDAT SP 800-22 and SP 800-90B implementations against NIST reference results.

The official NIST programs were not compiled or executed here. Instead, the HDAT implementations were run on the
reference data that NIST distributes with those programs, and their outputs were compared with NIST's own reference
results:

  SP 800-22: the five 1,000,000-bit sample files (data.pi, data.e, data.sha1, data.sqrt2, data.sqrt3) of the
  Statistical Test Suite 2.1.2 and the 16 p-values per file listed in Appendix B of SP 800-22 Rev. 1a.
  SP 800-90B: the eleven sample files of the usnistgov/SP800-90B_EntropyAssessment repository and the reference
  outputs (cpp/selftest/refdata/*.res) produced by the official non-IID program.

Data and reference outputs are public-domain NIST material, stored in data/nist_reference/.
Usage: python experiments/nist_known_answer.py
"""
import os, sys, re, json, math, time
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import nist80022 as N
from hdat import entropy_analysis as EA
REF = os.path.join(ROOT, "data", "nist_reference"); RES = os.path.join(ROOT, "results")

# SP 800-22 Rev. 1a, Appendix B (pp. B-1 to B-3), 16 reported p-values per sample file
APPB_TESTS = ["Frequency", "BlockFrequency(m=128)", "CusumForward", "CusumReverse", "Runs", "LongestRun", "Rank", "DFT",
              "NonOverlappingTemplate(m=9,B=000000001)", "OverlappingTemplate(m=9)", "Universal", "ApproximateEntropy(m=10)",
              "RandomExcursions(x=+1)", "RandomExcursionsVariant(x=-1)", "LinearComplexity(M=500)", "Serial(m=16,first)"]
APPB = {
    "data.pi":    [0.578211, 0.380615, 0.628308, 0.663369, 0.419268, 0.024390, 0.083553, 0.010186, 0.165757, 0.296897, 0.669012, 0.361595, 0.844143, 0.760966, 0.255475, 0.143005],
    "data.e":     [0.953749, 0.211072, 0.669887, 0.724266, 0.561917, 0.718945, 0.306156, 0.847187, 0.078790, 0.110434, 0.282568, 0.700073, 0.786868, 0.826009, 0.826335, 0.766182],
    "data.sha1":  [0.604458, 0.091517, 0.451231, 0.550134, 0.309757, 0.657812, 0.577829, 0.163062, 0.496601, 0.339426, 0.411079, 0.982885, 0.000000, 0.000000, 0.309412, 0.760793],
    "data.sqrt2": [0.811881, 0.833222, 0.879009, 0.957206, 0.313427, 0.012117, 0.823810, 0.581909, 0.569461, 0.791982, 0.130805, 0.884740, 0.216235, 0.566118, 0.317127, 0.861925],
    "data.sqrt3": [0.610051, 0.473961, 0.917121, 0.689519, 0.261123, 0.446726, 0.314498, 0.776046, 0.532235, 0.082716, 0.165981, 0.180481, 0.783283, 0.155066, 0.346469, 0.157500],
}


def read_sts(name, n=1_000_000):
    raw = open(os.path.join(REF, "sp800_22", name), "rb").read()
    if name == "data.sha1":                                    # binary file, most significant bit first
        bits = np.unpackbits(np.frombuffer(raw, np.uint8))
    else:                                                      # ASCII 0/1 with white space
        bits = np.frombuffer(raw, np.uint8); bits = bits[(bits == 48) | (bits == 49)] - 48
    return bits[:n].astype(np.uint8)


def sp80022_values(e):
    cs = N.cumulative_sums(e); re_ = N.random_excursions(e); rv = N.random_excursions(e, True)
    return [N.frequency(e), N.block_frequency(e, 128), cs[0], cs[1], N.runs(e), N.longest_run(e), N.rank(e), N.dft(e),
            N.non_overlapping(e, 9, 8)[0], N.overlapping(e, 9, 1032), N.universal(e), N.approximate_entropy(e),
            (np.nan if re_ is None else re_[4]), (np.nan if rv is None else rv[8]), N.linear_complexity(e, 500), N.serial(e)[0]]


# Three tests whose constants differ between the text of SP 800-22 Rev. 1a and the reference code STS 2.1.2.
# HDAT uses the constants printed in the specification; the variants below use those of the reference code
# (rank.c: exact rank probabilities; overlappingTemplateMatchings.c: pi computed by Pr(u, eta) with pi[5] = 1 - sum;
# linearComplexity.c: pi[0] = 0.01047). They are used only to explain the differences.
def rank_code_constants(e):
    def p_r(r):
        prod = 1.0
        for i in range(r):
            prod *= ((1 - 2.0 ** (i - 32)) ** 2) / (1 - 2.0 ** (i - r))
        return 2.0 ** (r * (64 - r) - 1024) * prod
    p32, p31 = p_r(32), p_r(31); p30 = 1 - p32 - p31
    Nm = e.size // 1024
    w = np.packbits(e[:Nm * 1024].reshape(Nm * 32, 32), axis=1).astype(np.uint64)
    ints = ((w[:, 0] << 24) | (w[:, 1] << 16) | (w[:, 2] << 8) | w[:, 3]).reshape(Nm, 32)
    rk = np.array([N._rank([int(x) for x in m]) for m in ints])
    F, F1 = (rk == 32).sum(), (rk == 31).sum()
    chi = (F - p32 * Nm) ** 2 / (p32 * Nm) + (F1 - p31 * Nm) ** 2 / (p31 * Nm) + (Nm - F - F1 - p30 * Nm) ** 2 / (p30 * Nm)
    return math.exp(-chi / 2)


def overlapping_code_constants(e, m=9, M=1032, K=5):
    lam = (M - m + 1) / 2 ** m; eta = lam / 2
    def Pr(u):
        if u == 0: return math.exp(-eta)
        return sum(math.exp(-eta - u * math.log(2) + l * math.log(eta) - math.lgamma(l + 1) + math.lgamma(u) - math.lgamma(l) - math.lgamma(u - l + 1)) for l in range(1, u + 1))
    pi = np.array([Pr(i) for i in range(K)]); pi = np.append(pi, 1 - pi.sum())
    Nb = e.size // M; v = np.zeros(K + 1)
    for b in e[:Nb * M].reshape(Nb, M): v[min((N._win(b, m) == 2 ** m - 1).sum(), K)] += 1
    from scipy.special import gammaincc
    return gammaincc(K / 2, ((v - Nb * pi) ** 2 / (Nb * pi)).sum() / 2)


def linear_complexity_code_constants(e, M=500):
    from scipy.special import gammaincc
    Nb = e.size // M; mu = M / 2 + (9 + (-1) ** (M + 1)) / 36 - (M / 3 + 2 / 9) / 2 ** M
    pi = np.array([0.01047, 0.03125, 0.125, 0.5, 0.25, 0.0625, 0.020833]); v = np.zeros(7)
    for b in e[:Nb * M].reshape(Nb, M):
        T = (-1) ** M * (N._bm(b.tolist()) - mu) + 2 / 9
        v[0 if T <= -2.5 else 1 if T <= -1.5 else 2 if T <= -0.5 else 3 if T <= 0.5 else 4 if T <= 1.5 else 5 if T <= 2.5 else 6] += 1
    return gammaincc(3, ((v - Nb * pi) ** 2 / (Nb * pi)).sum() / 2)


def constants_variant():
    rows = []
    for f, ref in APPB.items():
        e = read_sts(f)
        for t, fn in (("Rank", rank_code_constants), ("OverlappingTemplate(m=9)", overlapping_code_constants),
                      ("LinearComplexity(M=500)", linear_complexity_code_constants)):
            r = ref[APPB_TESTS.index(t)]; g = float(fn(e))
            rows.append(dict(file=f, test=t, nist_appendix_b=r, hdat_code_constants=g, abs_diff=abs(g - r)))
    V = pd.DataFrame(rows); V.to_csv(os.path.join(RES, "E22_sp800_22_code_constants.csv"), index=False)
    print(V.to_string()); return V


RES_KEYS = {"MCV": r"Literal Most Common Value Estimate: min entropy = ([0-9.eE+-]+)",
            "t-tuple": r"Literal t-Tuple Estimate: min entropy = ([0-9.eE+-]+)",
            "MultiMCW": r"Literal MultiMCW Prediction Estimate: min entropy = ([0-9.eE+-]+)",
            "Lag": r"Literal Lag Prediction Estimate: min entropy = ([0-9.eE+-]+)",
            "Markov": r"(?:Literal|Bitstring) Markov Estimate: min entropy = ([0-9.eE+-]+)"}


def read_res(path):
    txt = open(path).read(); m = re.search(r"Loaded (\d+) samples of (\d+) distinct (\d+)-bit-wide", txt)
    out = {"n": int(m.group(1)), "width": int(m.group(3))}
    for k, pat in RES_KEYS.items():
        mm = re.search(pat, txt); out[k] = float(mm.group(1)) if mm else np.nan
    return out


def main():
    t0 = time.time(); rows = []
    for f, ref in APPB.items():
        e = read_sts(f); got = sp80022_values(e)
        for t, r, g in zip(APPB_TESTS, ref, got):
            rows.append(dict(file=f, test=t, nist_appendix_b=r, hdat=float(g), abs_diff=abs(float(g) - r)))
        print(f, "SP 800-22 done", round(time.time() - t0), "s", flush=True)
    A = pd.DataFrame(rows); A.to_csv(os.path.join(RES, "E22_sp800_22_known_answer.csv"), index=False)
    constants_variant()

    rows = []
    for fn in sorted(os.listdir(os.path.join(REF, "sp800_90b", "refdata"))):
        ref = read_res(os.path.join(REF, "sp800_90b", "refdata", fn)); w = ref["width"]
        s = np.frombuffer(open(os.path.join(REF, "sp800_90b", fn.replace(".res", ".bin")), "rb").read(), np.uint8)
        s = (s & ((1 << w) - 1)).astype(np.int64)[:ref["n"]]
        bits = s if w == 1 else ((s[:, None] >> np.arange(w - 1, -1, -1)) & 1).ravel()
        got = {"MCV": EA.mcv(s), "t-tuple": EA.t_tuple(s), "Lag": EA.lag_predictor(s), "MultiMCW": EA.multi_mcw(s),
               "Markov": EA.markov_bits(bits)}
        for k, g in got.items():
            r = ref[k]; scale = 1.0 if (k == "Markov" or w == 1) else float(w)
            rows.append(dict(file=fn.replace(".res", ".bin"), width=w, n=ref["n"], estimator=k, nist_reference=r, hdat=float(g),
                             abs_diff=abs(float(g) - r), rel_diff=abs(float(g) - r) / max(abs(r), 1e-12)))
        print(fn, "SP 800-90B done", round(time.time() - t0), "s", flush=True)
    B = pd.DataFrame(rows); B.to_csv(os.path.join(RES, "E22_sp800_90b_known_answer.csv"), index=False)

    summ = {"sp800_22": {"n_values": int(len(A)), "max_abs_diff": float(A.abs_diff.max()),
                         "n_within_1e-6": int((A.abs_diff <= 1e-6).sum()), "n_within_1e-4": int((A.abs_diff <= 1e-4).sum()),
                         "n_within_1e-2": int((A.abs_diff <= 1e-2).sum()),
                         "same_decision_alpha_0.01": int(((A.hdat >= 0.01) == (A.nist_appendix_b >= 0.01)).sum()),
                         "per_test_max_abs_diff": A.groupby("test").abs_diff.max().to_dict()},
            "sp800_90b": {"n_values": int(len(B)), "per_estimator_max_abs_diff": B.groupby("estimator").abs_diff.max().to_dict(),
                          "per_estimator_max_rel_diff": B.groupby("estimator").rel_diff.max().to_dict(),
                          "n_within_1e-6": int((B.abs_diff <= 1e-6).sum()), "n_within_rel_1pct": int((B.rel_diff <= 0.01).sum())}}
    json.dump(summ, open(os.path.join(RES, "E22_known_answer_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1)); print(A.to_string()); print(B.to_string())


if __name__ == "__main__":
    main()
