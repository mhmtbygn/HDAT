"""Check the principal values reported in the manuscript against the stored outputs (no rerun of experiments).
Usage: python verify_results.py
"""
import os, json
from collections import Counter
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(ROOT, "results"); T = os.path.join(ROOT, "tables"); H = os.path.join(ROOT, "heldout")
ok = []


def check(name, cond):
    ok.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name)


def load(p):
    with open(p) as f:
        return json.load(f)


# E1 (matched perturbations): frozen NPCR of the plaintext-hashing schemes
e1 = pd.read_csv(os.path.join(T, "T_E1_ablation_summary.csv"))
fr = e1[(e1.config == "frozen") & (e1.metric == "npcr_byte")].set_index("scheme")["mean"] * 100
hashing = fr.drop(["S1", "S5", "S9"])                      # S1, S5 and S9 do not hash the plaintext (HDC not applicable)
low = hashing[hashing < 0.5]
check("E1: 9 of 11 plaintext-hashing schemes with frozen NPCR 0.00203-0.427%",
      len(hashing) == 11 and len(low) == 9 and round(low.min(), 5) == 0.00203 and round(low.max(), 3) == 0.427)
check("E1: S8 frozen NPCR 97.36%, S10 76.83%", round(fr["S8"], 2) == 97.36 and round(fr["S10"], 2) == 76.83)
hdi = pd.read_csv(os.path.join(T, "T_HDI.csv")).set_index("scheme")
check("E1: HDI exactly 0 for S1, S5 and S9 (matched perturbations)", (hdi.loc[["S1", "S5", "S9"], "HDI"] == 0).all())
# E10: round trips, S13 under three conditions
e10 = pd.read_csv(os.path.join(R, "E10_roundtrip.csv"))
s13 = e10[e10.scheme == "S13"].groupby("condition").exact.sum().to_dict()
check("E10: S13 printed 0/30, corrected without side information 22/30, with true side information 30/30",
      s13 == {"printed_in_place_arnold": 0, "corrected_no_side_information": 22, "corrected_true_side_information": 30})
check("E10: S6 0/30; the other twelve schemes 30/30",
      e10[(e10.scheme == "S6")].exact.sum() == 0 and
      (e10[~e10.scheme.isin(["S6", "S13"])].groupby("scheme").exact.sum() == 30).all())
# E18: keyless counter-hash null cipher
nc = pd.read_csv(os.path.join(R, "E18_null_cipher.csv"))
g = nc[(nc["size"] == 128) & (nc.variant == "no key")]
check("E18: keyless null cipher NPCR 99.6125%, UACI 33.4631%, entropy 7.9925",
      round(100 * g.npcr_byte.mean(), 4) == 99.6125 and round(100 * g.uaci.mean(), 4) == 33.4631 and round(g.entropy.mean(), 4) == 7.9925)
# E20: equivalence and one-sided EAC tests
e20 = pd.read_csv(os.path.join(T, "T_E20_equivalence.csv"))
check("E20: 68 of 84 equivalence decisions (NPCR, UACI, entropy)", len(e20) == 84 and int(e20.equivalent_holm.sum()) == 68)
eac = pd.read_csv(os.path.join(T, "T_E20_eac.csv"))
check("E20: EAC one-sided tests, 40 of 42 non-inferior, 0 superior",
      len(eac) == 42 and int(eac.noninferior.sum()) == 40 and int(eac.superior.sum()) == 0)
# E21, E22
e21 = pd.read_csv(os.path.join(R, "E21_s12_sensitivity.csv"))
check("E21: 144 records, frozen NPCR = 1/4096", len(e21) == 144 and (e21[e21.config == "frozen"].npcr_percent == 100 / 4096).all())
k = load(os.path.join(R, "E22_known_answer_summary.json"))
check("E22: 80 of 80 SP 800-22 decisions identical", k["sp800_22"]["same_decision_alpha_0.01"] == 80)
# E23: the three diffusion-related rules of the knowledge base on the reference ciphers
c = load(os.path.join(R, "E23_calibration.json"))
cm = lambda key: (c[key]["TP"], c[key]["FP"], c[key]["TN"], c[key]["FN"])
check("E23: HDC 5/0/14/0, LC 5/0/14/0, GDC 5/2/12/0 (TP/FP/TN/FN)",
      cm("HDC_vs_L1") == (5, 0, 14, 0) and cm("LC_vs_L1") == (5, 0, 14, 0) and cm("GDC_vs_L1") == (5, 2, 12, 0))
check("E23: single-perturbation LC variant 2/0/14/3", cm("LC_single_perturbation_variant_vs_L1") == (2, 0, 14, 3))
ref = pd.read_csv(os.path.join(R, "E23_reference_summary.csv")); det = ref[ref.deterministic]
check("E23: battery accepts 10 deterministic ciphers, 5 without intrinsic diffusion",
      det.battery_pass.sum() == 10 and (det.battery_pass & (det.L1_intrinsic_diffusion == 0)).sum() == 5)
# E24
s8 = load(os.path.join(R, "E24_published_ablation.json"))["S8_reproduced_lsb"]
check("E24: S8 frozen NPCR 100% in 120 of 120 trials", s8["n"] == 120 and s8["frozen_share_exactly_100"] == 1.0)
# Certificates, subsets and threshold scope
cert = load(os.path.join(R, "certificates.json")); cnt = Counter(x["status"] for x in cert)
check("Certificates: 126 records (71 C, 19 V, 12 CV, 20 IE, 4 NA)", len(cert) == 126 and
      (cnt["Contradicted"], cnt["Verified"], cnt["Conditionally verified"], cnt["Insufficient evidence"], cnt["Not applicable"]) == (71, 19, 12, 20, 4))
check("Certificates: every record carries a reconstruction level A-D", all(x.get("reconstruction_level") in "ABCD" for x in cert))
sub = load(os.path.join(R, "subset_findings.json"))
check("Subsets: 9/11 all schemes, 8/10 without S6, 4/5 levels A and B, 3/4 with numerical agreement",
      [(sub[k]["frozen_npcr_below_0_5_percent"], sub[k]["with_plaintext_derivation"]) for k in ("all", "without_S6", "levels_A_B", "levels_A_B_numerical_agreement")] == [(9, 11), (8, 10), (4, 5), (3, 4)])
import pandas as _pd
k25 = _pd.read_csv(os.path.join(T, "T_E25_key_robustness.csv")); fz = k25[k25.config == "frozen"]
check("E25: 100 keys for S8, S9, S10, S12, S14; no key changes a hash-dependency decision",
      sorted(fz.scheme) == sorted(["S8", "S9", "S10", "S12", "S14"]) and (fz.n_keys == 100).all() and (fz.keys_changing_hdc_decision == 0).all())
ts = load(os.path.join(R, "threshold_scope.json"))
check("Threshold scope: 0 of 28 HDC/LC verdicts change under size-specific critical values",
      ts["n_decisions"] == 28 and ts["changed_single"] == 0 and ts["changed_mean"] == 0)
# Held-out plug-in designs
ho = load(os.path.join(H, "heldout_report.json"))
check("Held-out S15/S16: 6 of 6 pre-registered verdicts, inference code unchanged since freeze",
      ho["matched"] == ho["n"] == 6 and ho["code_changed_since_freeze"] == [])
print(f"{sum(ok)} of {len(ok)} checks passed")
raise SystemExit(0 if all(ok) else 1)
