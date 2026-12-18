"""Tables of the Supplementary Material (manuscript/supp.json), formatted from results/ and tables/."""
import os, sys, json, glob
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat.ciphers import ASSUMPTIONS
from hdat.certificates import CERTS

R = lambda f: os.path.join(ROOT, "results", f)
T = lambda f: os.path.join(ROOT, "tables", f)
CFG_NAME = {"full": "Full", "frozen": "Hash frozen", "hashfree": "Hash removed", "chaosfree": "Chaos replaced", "hashonly": "Hash only",
            "frozen_chaosfree": "Frozen, chaos replaced", "constant": "Constant key", "random": "Random keystream", "counterhash": "Counter hash"}
SCH = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14"]


def f(x, d=4):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def pc(x, d=4):
    return f(100 * x, d)


def build():
    S = []
    S.append({"title": "S1. Reproduction assumptions", "intro": "Every unspecified or ambiguous step of the published descriptions was replaced by the assumption below. The statements of the manuscript apply to the published descriptions as re-implemented with these assumptions.",
              "tables": [{"caption": "Assumptions adopted in the re-implementations.", "header": ["ID", "Assumption"], "rows": [[s, ASSUMPTIONS[s]] for s in SCH], "widths": [700, 8372]}]})
    d = pd.read_csv(T("T_E1_ablation_summary.csv"))
    tabs = []
    for s in SCH:
        rows = []
        for c in CFG_NAME:
            g = d[(d.scheme == s) & (d.config == c)].set_index("metric")
            if not len(g): continue
            rows.append([CFG_NAME[c]] + [f"{pc(g.loc[k, 'mean'])} ± {pc(g.loc[k, 'sd'])}" for k in ["npcr_byte", "uaci", "bhd"]] +
                        [f"[{pc(g.loc['npcr_byte', 'ci_lo'])}, {pc(g.loc['npcr_byte', 'ci_hi'])}]", f(g.loc["entropy", "mean"]), f(g.loc["corr_h", "mean"])])
        tabs.append({"caption": f"{s}: ablation summary at 128 × 128 (mean ± SD over 120 tests; 95% hierarchical bootstrap interval of NPCR; entropy in bits).",
                     "header": ["Configuration", "NPCR (%)", "UACI (%)", "Bit Hamming distance (%)", "NPCR 95% CI (%)", "Entropy", "Horizontal correlation"],
                     "rows": rows, "widths": [1700, 1500, 1500, 1500, 1500, 700, 672]})
    S.append({"title": "S2. Ablation summaries", "intro": "Complete results of the factorial ablation for each scheme and configuration. Medians, minima and maxima are in tables/T_E1_ablation_summary.csv.", "tables": tabs})
    pr = pd.read_csv(T("T_E1_wu_pass_rates.csv"))
    rows = [[r.scheme, CFG_NAME[r.config], f"{100 * r.npcr_pass:.1f}", f"{100 * r.uaci_pass:.1f}", f"{r.p_npcr_fail_excess:.3g}", f"{r.p_uaci_fail_excess:.3g}"] for r in pr.itertuples()]
    S.append({"title": "S3. Pass rates against the Wu et al. criteria", "intro": "Share of the 120 differential tests per scheme and configuration that reached the NPCR critical value and fell inside the UACI acceptance interval for 128 × 128 images at α = 0.05, and binomial probability of at least the observed number of failures when 5% are expected.",
              "tables": [{"caption": "Pass rates against the Wu et al. criteria.", "header": ["ID", "Configuration", "NPCR pass (%)", "UACI pass (%)", "p (NPCR failures)", "p (UACI failures)"], "rows": rows, "widths": [600, 2200, 1500, 1500, 1636, 1636]}]})
    t1 = pd.read_csv(T("T_E1_full_vs_frozen_tests.csv")); t2 = pd.read_csv(T("T_E1_hash_x_chaos_interaction.csv"))
    rows1 = [[r.scheme, r.metric.replace("npcr_byte", "NPCR").replace("uaci", "UACI"), f"{100 * r.mean_diff:.4f}", f"{r.p_perm:.2g}", f"{r.p_holm:.2g}", f"{r.cohen_dz:.2f}", f"{r.cliffs_delta:.3f}"] for r in t1.itertuples()]
    rows2 = [[r.scheme, r.metric.replace("npcr_byte", "NPCR").replace("uaci", "UACI"), f"{100 * r.interaction:.4f}", f"{100 * r.chaos_effect_full:.4f}", f"{100 * r.chaos_effect_frozen:.4f}", f"{r.p_perm:.2g}", f"{r.p_holm:.2g}"] for r in t2.itertuples()]
    S.append({"title": "S4. Statistical tests", "intro": "Image-level paired sign-flip permutation tests (20,000 permutations) with Holm adjustment within each family, effect sizes, and the hash × chaos interaction contrast of Eq. (12) of the manuscript.",
              "tables": [{"caption": "Full against hash-frozen configuration (difference in percentage points).", "header": ["ID", "Metric", "Mean difference", "p", "Holm p", "Cohen dz", "Cliff δ"], "rows": rows1, "widths": [600, 900, 1700, 1300, 1300, 1600, 1672]},
                         {"caption": "Hash × chaos interaction contrast (percentage points).", "header": ["ID", "Metric", "Interaction", "Chaos effect, full", "Chaos effect, frozen", "p", "Holm p"], "rows": rows2, "widths": [600, 900, 1500, 1700, 1700, 1300, 1372]}]})
    sv = pd.read_csv(T("T_E2_seed_variability.csv")); ks = pd.read_csv(T("T_E3_key_sensitivity.csv"))
    rows1 = [[r.scheme, CFG_NAME[r.config], pc(r.mean), pc(r.std), pc(r.min), pc(r.max)] for r in sv.itertuples()]
    ks = ks[ks.metric == "npcr_byte"]
    rows2 = [[r.scheme, pc(r.mean), pc(r.sd), pc(r.median), pc(r.min), pc(r.max), f"[{pc(r.ci_lo)}, {pc(r.ci_hi)}]"] for r in ks.itertuples()] + [["S6", "No user key in the published key schedule", "", "", "", "", ""]]
    S.append({"title": "S5. Perturbation seeds and key sensitivity", "intro": "Variability of mean NPCR across five seeds of 20 perturbations, and NPCR between ciphertexts obtained with keys that differ in one bit within the key bytes read by each key schedule (30 keys).",
              "tables": [{"caption": "NPCR (%) of seed means.", "header": ["ID", "Configuration", "Mean", "SD", "Minimum", "Maximum"], "rows": rows1, "widths": [700, 2000, 1600, 1600, 1586, 1586]},
                         {"caption": "Key sensitivity, NPCR (%).", "header": ["ID", "Mean", "SD", "Median", "Minimum", "Maximum", "95% CI"], "rows": rows2, "widths": [600, 1200, 1100, 1200, 1200, 1200, 2572]}]})
    e4 = pd.read_csv(T("T_E4_size_sweep.csv"))
    rows = [[r.scheme, str(r.size), f"{r.units:,}", f"{r.changed_mean:.1f}", f"{r.changed_min:.0f}", f"{r.changed_max:.0f}", f"{100 * r.frac_mean:.5f}", f"{r.time_s:.3f}", f"{r.beta:.2f}"] for r in e4.itertuples()]
    S.append({"title": "S6. Size sweep", "intro": "Bytes changed by a one-bit plaintext change with the hash frozen (3 images × 5 perturbations per size); IDImax and IDImin are the largest and smallest changed fractions; β is the diffusion exponent.",
              "tables": [{"caption": "Hash-frozen size sweep.", "header": ["ID", "Side", "Bytes", "Changed (mean)", "Changed (min)", "Changed (max)", "Changed fraction (%)", "Encryption time (s)", "β"], "rows": rows, "widths": [500, 700, 1300, 1100, 1000, 1000, 1400, 1200, 872]}]})
    dd = {}
    for p in sorted(glob.glob(R("E5_ddg_*.json"))):
        dd.update(json.load(open(p)))
    rows = []
    for s in SCH:
        if s not in dd: continue
        for cfg in ["full", "frozen"]:
            for kind in ["functional", "envelope"]:
                g = dd[s][cfg][kind]
                rows.append([s, cfg.replace("full", "Full").replace("frozen", "Hash frozen"), kind, str(g["edges"]), f(g["density"]), f"{g['out_degree_mean']:.1f}", str(g["out_degree_max"]), str(g["in_degree_max"]),
                             str(g["weak_components"]), str(g["strong_components"]), str(g["largest_scc"]), str(g["diameter_largest_scc"]), f"{g['avg_shortest_path_largest_scc']:.2f}",
                             f(g["spectral_radius_over_n"]), f"{g['outdegree_entropy_bits']:.2f}", str(g["closure_depth"])])
    S.append({"title": "S7. Differential dependency graph metrics", "intro": "All metrics of the functional and envelope DDGs (16 × 16 images, byte units, bits 0 and 7; envelope over three base images for the frozen configuration, one for the full configuration).",
              "tables": [{"caption": "DDG metrics.", "header": ["ID", "Config.", "Graph", "Edges", "Density", "Mean out-degree", "Max out-degree", "Max in-degree", "Weak comp.", "Strong comp.", "Largest SCC", "Diam.", "ASPL", "ρ/n", "Out-degree entropy", "Closure depth"],
                          "rows": rows, "widths": [420, 700, 750, 550, 600, 550, 550, 550, 500, 550, 550, 450, 500, 600, 650, 600], "small": True}]})
    e6 = pd.read_csv(T("T_E6_controls.csv"))
    rows = []
    for c, g in e6.groupby("control", sort=False):
        g = g.set_index("metric")
        rows.append([c, pc(g.loc["npcr_byte", "mean"]), pc(g.loc["uaci", "mean"]), pc(g.loc["bhd", "mean"]), f(g.loc["entropy", "mean"]), f(g.loc["corr_h", "mean"])])
    S.append({"title": "S8. Control ciphers", "intro": "Differential statistics of the control ciphers (128 × 128 colour images; 30 images × 2 perturbations). Low NPCR under a fixed nonce, IV or keystream is the expected behaviour of a correct stream cipher and is not a vulnerability.",
              "tables": [{"caption": "Control ciphers (means).", "header": ["Control", "NPCR (%)", "UACI (%)", "Bit Hamming distance (%)", "Entropy", "Horizontal correlation"], "rows": rows, "widths": [3200, 1200, 1200, 1400, 900, 1172]}]})
    if os.path.exists(R("E7_nist_multiseq.json")):
        e7 = json.load(open(R("E7_nist_multiseq.json")))
        streams = [k for k, v in e7.items() if v.get("_sequences")]
        tests = [t for t in next(iter(e7.values())).keys() if not t.startswith("_")]
        rows = []
        for t in tests:
            row = [t]
            for k in streams:
                x = e7[k].get(t, {})
                row.append("n/a" if not x.get("applicable") else f"{x['pass_proportion_min']:.2f}{'' if x['passed'] else ' ✗'}")
            rows.append(row)
        short = {"Camera: 11-bit coordinates": "Raw 11-bit", "Camera: coordinates mod 256": "Raw mod 256", "Camera: least significant bit": "Raw LSB", "Camera: sign of change": "Raw sign",
                 "Camera: SHA-512 conditioned": "SHA-512 cond.", "SHA-256 counter": "SHA-256 ctr", "SHA-512 counter": "SHA-512 ctr", "OS CSPRNG": "OS", "PCG64": "PCG64", "Logistic map (threshold)": "Logistic"}
        w = int(7072 / max(1, len(streams)))
        S.append({"title": "S9. NIST SP 800-22 results per test", "intro": "Lowest pass proportion over the sub-tests of each test (30 sequences of 262,144 bits per stream; α = 0.01); ✗ marks a test that failed the multi-sequence criterion. n/a: test not applicable to any sequence.",
                  "tables": [{"caption": "Lowest pass proportion per test and stream.", "header": ["Test"] + [short.get(k, k) for k in streams], "rows": rows, "widths": [2000] + [w] * len(streams), "small": True}]})
    s8 = pd.read_csv(R("E8_camera_sensitivity.csv"))
    rows = [[r["variant"], f"{int(r['coords']):,}", f"{int(r['red']):,}", f"{int(r['green']):,}", f(r["mcv_marginal_raw"], 2), f(r["est_MCV"], 2), f(r["est_t-tuple"], 2),
             f(r["est_Lag"], 2), f"{r['budget_bits']:,.0f}", f(r["budget_bits"] / 1080618, 2)] for _, r in s8.iterrows()]
    e8 = json.load(open(R("E8_entropy.json")))
    rows2 = [[k.replace("_", " "), str(v["below"]), str(v["above"]), "rejected" if v["reject"] else "not rejected"] for k, v in e8["iid_screen"].items()]
    S.append({"title": "S10. Entropy-source assessment of the S1 camera model", "intro": "Sample counts and min-entropy estimates (bits per sample; coordinates reduced modulo 256 except the marginal estimate on raw coordinates) under one-factor-at-a-time variations of the calibrated camera model, and the IID permutation screen (200 shuffles) of the baseline.",
              "tables": [{"caption": "Camera-model sensitivity.", "header": ["Variant", "Coordinates", "Red", "Green", "Marginal MCV, raw", "MCV", "t-tuple", "Lag predictor", "Budget (bits)", "ESC"], "rows": rows, "widths": [1500, 1000, 850, 850, 900, 700, 700, 800, 1072, 700]},
                         {"caption": "IID permutation screen of the baseline stream (number of shuffles with a smaller or larger statistic).", "header": ["Statistic", "Below", "Above", "Decision"], "rows": rows2, "widths": [3500, 1500, 1500, 2572]}]})
    e11 = pd.read_csv(R("E11_runtime.csv")).groupby("scheme").agg(t=("time_s", "median"), tmax=("time_s", "max"), mem=("peak_mem_MB", "max")).reset_index()
    rows = [[r.scheme, f"{r.t:.3f}", f"{r.tmax:.3f}", f"{r.mem:.1f}"] for r in e11.itertuples()]
    e13 = json.load(open(R("E13_s3_sync.json")))
    rows2 = [["Parameter sets", str(e13["n"])], ["Any pair synchronised", str(e13["any_pair_synchronised"])], ["Sites 1 and 2", str(e13["x1_x2"])], ["Sites 1 and 3", str(e13["x1_x3"])],
             ["Sites 2 and 3", str(e13["x2_x3"])], ["Published parameters: largest |x1 − x2|", f"{e13['published_parameters']['d12']:.3g}"], ["Published parameters: largest |x1 − x3|", f"{e13['published_parameters']['d13']:.3g}"]]
    S.append({"title": "S11. Runtime, memory and lattice synchronisation", "intro": "Encryption time and peak Python memory of the re-implementations at 128 × 128 (three repetitions; pure Python, not optimised), and synchronisation of the S3 lattice sites over 2,000 iterations after the 1,000-step transient (synchronised: largest difference below 10^−12).",
              "tables": [{"caption": "Runtime and memory.", "header": ["ID", "Median time (s)", "Largest time (s)", "Peak memory (MB)"], "rows": rows, "widths": [1000, 2700, 2700, 2672]},
                         {"caption": "Synchronisation of the S3 coupled map lattice.", "header": ["Quantity", "Value"], "rows": rows2, "widths": [6000, 3072]}]})
    certs = json.load(open(R("certificates.json")))
    def ev(e):
        s = json.dumps(e, default=float)
        return s if len(s) < 260 else s[:257] + "…"
    rows = [[c["scheme"], c["name"], c["status"], c["premise"] or "", c["explanation"], c.get("reconstruction_level") or ""] for c in certs]
    S.append({"title": "S12. Certificate evidence", "intro": "Every certificate with its status, the premise of the knowledge base that decided it, the generated explanation and the reconstruction level of the scheme. The complete evidence and provenance are in results/certificates.json.",
              "tables": [{"caption": "Certificates.", "header": ["ID", "Certificate", "Status", "Premise", "Explanation", "Level"], "rows": rows, "widths": [450, 1200, 1100, 700, 4822, 800], "small": True}]})
    # S13: mechanisms of S7-S10
    e14 = json.load(open(R("E14_new_schemes.json"))); e15 = json.load(open(R("E15_s9_cpa.json")))
    fb = pd.read_csv(R("E14_s9_fallback.csv"))
    rows = [[str(r["size"]), str(r["key"]), str(int(r["rows_fallback"])), str(int(r["cols_fallback"]))] for _, r in fb.iterrows()]
    g7 = e14["S7_published"]["rows"]
    rows2 = [[r["image"], r["channel"], f"{r['npcr']:.4f}", "yes" if r["npcr_pass"] else "no", f"{r['uaci']:.4f}", "yes" if r["uaci_pass"] else "no"] for r in g7]
    rows3 = [[str(r["size"]), str(r["chosen_plaintexts"]), f"{100 * r['recovered_fraction']:.1f}"] for r in e15]
    ch = pd.read_csv(R("E14_s10_chain.csv"))
    rows4 = [["Tests", str(len(ch))], ["NPCR, minimum (%)", f"{100 * ch.npcr.min():.2f}"], ["NPCR, mean (%)", f"{100 * ch.npcr.mean():.2f}"], ["NPCR, maximum (%)", f"{100 * ch.npcr.max():.2f}"],
             ["Share of positions obeying d(l) = d(l−1) ⊕ d(l−2), minimum (%)", f"{100 * ch.fibonacci_xor_share.min():.2f}"], ["Distinct nonzero differences, maximum", str(int(ch.distinct_differences.max()))]]
    S.append({"title": "S13. Mechanisms of S7–S10", "intro": "Supporting data for Propositions 6–9 of the manuscript: coordinates of the S9 permutation that the printed map could not supply (filled in ascending order), the published S7 differential values against the Wu et al. criteria for 256 × 256 images, the chosen-plaintext attack on S9 and the XOR-chain differential of S10 with the hash frozen.",
              "tables": [{"caption": "S9: coordinates supplied by the ordered fill (rows, columns) per image side and key.", "header": ["Side", "Key", "Rows filled", "Columns filled"], "rows": rows, "widths": [1500, 3000, 2286, 2286]},
                         {"caption": "S7: published NPCR and UACI (%) of Table 6 of Guesmi et al. against the Wu et al. criteria (256 × 256, α = 0.05).", "header": ["Image", "Channel", "NPCR", "NPCR passes", "UACI", "UACI inside interval"], "rows": rows2, "widths": [1500, 1000, 1500, 1500, 1500, 2072]},
                         {"caption": "S9: chosen-plaintext attack.", "header": ["Side", "Chosen plaintexts", "Recovered values (%)"], "rows": rows3, "widths": [3000, 3000, 3072]},
                         {"caption": "S10: hash-frozen differential of the XOR chain (128 × 128).", "header": ["Quantity", "Value"], "rows": rows4, "widths": [6000, 3072]}]})
    # S14-S16: Theorem 4 test, null cipher, mechanisms of S11-S14
    inv = pd.read_csv(T("T_E16_invariance.csv"))
    rows = [[r.scheme, r["class"], str(r.units), f"{r.changed_min:,}", f"{r.changed_max:,}", str(r.key_range_max), f"{100 * r.key_invariant_share:.0f}", f"{r.generator_gap_max:.1f}",
             pc(r.npcr_frozen_mean), pc(r.npcr_pcg_mean)] for _, r in inv.iterrows()]
    S.append({"title": "S14. Test of the hash-removal theorem", "intro": "Ten one-bit changes of one 64 × 64 image (colour for colour schemes) encrypted with the hash frozen under ten keys, with the scheme's chaotic generator and with PCG64 (Theorem 4 of the manuscript).",
              "tables": [{"caption": "Bytes changed with the hash frozen.", "header": ["ID", "Class", "Bytes", "Changed, min", "Changed, max", "Range over keys", "Changes invariant over keys (%)", "Generator gap", "NPCR chaotic (%)", "NPCR PCG64 (%)"],
                          "rows": rows, "widths": [500, 950, 700, 900, 900, 900, 1100, 900, 1100, 1122]}]})
    nc = pd.read_csv(T("T_E18_null_cipher.csv"))
    rows = [[r.variant, str(int(r["size"])), str(int(r.n)), f"{pc(r.npcr)} ± {pc(r.npcr_sd)}", f"{pc(r.uaci)} ± {pc(r.uaci_sd)}", f(r.entropy), f(r.entropy_min), f(r.corr_absmax), f(r.chi2, 1),
             f"{100 * r.npcr_pass:.1f}", f"{100 * r.uaci_pass:.1f}", f"{100 * r.exact:.0f}"] for _, r in nc.iterrows()]
    S.append({"title": "S15. Counter-hash null cipher", "intro": "C = P xor (h1 || h2 || ...), h_t = SHA-512(SHA-256(P) || k || t), t = 1, 2, 3, ...; no chaotic system, no permutation, no diffusion; k empty in the keyless variant. 30 grey and 30 colour images per size, two one-bit changes each.",
              "tables": [{"caption": "Null cipher against the standard battery.", "header": ["Variant", "Side", "Tests", "NPCR (%)", "UACI (%)", "Entropy", "Entropy, min", "Largest |r|", "χ²", "NPCR pass (%)", "UACI pass (%)", "Exact decryption (%)"],
                          "rows": rows, "widths": [700, 500, 550, 1150, 1150, 650, 650, 650, 600, 650, 650, 772], "small": True}]})
    e19 = json.load(open(R("E19_s11_s14.json")))
    rows1 = [[str(r["image"]), f"{r['u_final']:.3g}", str(r["first_index_u1e8_above_2p53"]), f"{100 * r['flip_ones_first_1000']:.1f}", f"{100 * r['flip_ones_after']:.2f}", "yes" if r["xyz_bounded"] else "no"] for r in e19["S12_u"]]
    rows2 = [[str(r["iterations"]), str(r["pixels"]), str(r["labels_surviving"]), str(r["labels_lost"]), str(r["positions_differing_from_permutation"])] for r in e19["S13_arnold"]]
    rows3 = [[r["image"], str(r["size"]), f"{r['npcr']:.4f}", f"{r['npcr_z']:.1f}", f"{r['uaci']:.4f}", f"{r['uaci_z']:.1f}", "yes" if r["uaci_inside"] else "no"] for r in e19["S9_table8"]["rows"]] + \
            [["S13 image " + r["image"], "225", f"{r['npcr']:.2f}", "–", f"{r['uaci']:.2f}", f"{r['uaci_z']:.1f}", "yes" if r["uaci_inside"] else "no"] for r in e19["S13_table4"]["rows"]]
    S.append({"title": "S16. Mechanisms of S11–S14 and published values of S9 and S13", "intro": "The unbounded state variable u of the S12 system and its effect on the flip decision (256 × 256 runs); the in-place Arnold update of S13 executed as printed (64 × 64); published plaintext-sensitivity values of S9 (Table 8 of the publication) and S13 (Table 4) against the Wu et al. criteria; z: standard deviations from the random-cipher expectation.",
              "tables": [{"caption": "S12: the u component.", "header": ["Run", "Final |u|", "Step where 1e8 |u| > 2^53", "Flip ones, first 1000 (%)", "Flip ones afterwards (%)", "x, y, z bounded"], "rows": rows1, "widths": [700, 1500, 1800, 1700, 1700, 1672]},
                         {"caption": "S13: Arnold update as printed (S(x′, y′) = S(x, y) in place).", "header": ["Iterations", "Pixels", "Original pixels surviving", "Original pixels lost", "Positions differing from the true permutation"], "rows": rows2, "widths": [1300, 1300, 2000, 2000, 2472]},
                         {"caption": "Published values of S9 and S13.", "header": ["Image", "Side", "NPCR (%)", "NPCR z", "UACI (%)", "UACI z", "UACI inside interval"], "rows": rows3, "widths": [1800, 700, 1200, 1000, 1200, 1100, 2072]}]})
    return S


if __name__ == "__main__":
    S = build()
    json.dump(S, open(os.path.join(ROOT, "manuscript", "supp.json"), "w"), indent=1, ensure_ascii=False, default=str)
    print(len(S), "sections")
