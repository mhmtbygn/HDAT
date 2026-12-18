"""Collect every number and table quoted in the manuscript from results/ and tables/ (manuscript/values.json).

reproduce_paper.py recomputes these values and checks that each printed string occurs in the manuscript."""
import os, sys, json, math
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import metrics as MT
from hdat import statistical_analysis as SA

R = lambda f: os.path.join(ROOT, "results", f)
T = lambda f: os.path.join(ROOT, "tables", f)
SCH = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14"]
OLD = ["S1", "S2", "S3", "S4", "S5", "S6"]; NEW = ["S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14"]


def pct(x, d=4):
    return f"{100 * x:.{d}f}"


def spct(x):
    """Percentage with three significant figures for small values."""
    v = 100 * x
    if v == 0:
        return "0"
    if abs(v) >= 1:
        return f"{v:.2f}"
    return f"{v:.{max(2, 2 - int(math.floor(math.log10(abs(v)))))}f}"


def mz(x):
    """Signed decimal string with a true minus sign and without negative zero."""
    x = x.strip()
    if x.startswith("-") and float(x) == 0:
        x = x[1:]
    return x.replace("-", "−")


def pfmt(p):
    if p < 0.001:
        return "< 0.001"
    return f"= {p:.3f}"


def sci(p):
    e = int(math.floor(math.log10(p))); m = p / 10 ** e
    return f"{m:.1f} × 10^{e}"


def compute():
    V, TB = {}, {}
    d = pd.read_csv(T("T_E1_ablation_summary.csv"))
    m = lambda s, c, k: float(d[(d.scheme == s) & (d.config == c) & (d.metric == k)]["mean"].iloc[0])
    hd = pd.read_csv(T("T_HDI.csv")).set_index("scheme")
    tests = pd.read_csv(T("T_E1_full_vs_frozen_tests.csv"))
    inter = pd.read_csv(T("T_E1_hash_x_chaos_interaction.csv"))
    summ = json.load(open(R("summary.json")))
    V["n_images"] = "30"; V["n_configs"] = "nine"; V["n_controls"] = "19"
    w = summ["wu_128_alpha05"]; V["wu128_npcr"] = pct(w["npcr_star"]); V["wu128_lo"] = pct(w["uaci_lo"]); V["wu128_hi"] = pct(w["uaci_hi"])
    hashdep = [x for x in SCH if x not in ("S1", "S5", "S9", "S8")]
    V["hashdep_list"] = ", ".join(hashdep[:-1]) + " and " + hashdep[-1]; V["n_hashdep"] = str(len(hashdep))
    fulls = [m(s, "full", "npcr_byte") for s in hashdep]; froz = [m(s, "frozen", "npcr_byte") for s in hashdep]
    V["npcr_full_range"] = f"{100 * min(fulls):.2f}–{100 * max(fulls):.2f}"
    V["npcr_frozen_min"] = spct(min(froz)); V["npcr_frozen_max"] = spct(max(froz))
    hd_loc = [x for x in hashdep if x != "S10"]; fz2 = [m(s_, "frozen", "npcr_byte") for s_ in hd_loc]
    V["n_hashdep_local"] = str(len(hd_loc)); V["hashdep_local_list"] = ", ".join(hd_loc[:-1]) + " and " + hd_loc[-1]
    V["npcr_frozen_local_min"] = spct(min(fz2)); V["npcr_frozen_local_max"] = spct(max(fz2))
    V["n_schemes"] = str(len(SCH)); V["n_certs"] = str(9 * len(SCH))
    V["hdi_min_hashdep"] = f"{min(hd.loc[hashdep, 'HDI']):.3f}"; V["hdi_max_hashdep"] = f"{max(hd.loc[hashdep, 'HDI']):.3f}"
    th = tests[tests.scheme.isin(hashdep)]; V["p_holm_max_hashdep"] = pfmt(th.p_holm.max())
    V["hdi_S1"] = f"{hd.loc['S1', 'HDI']:.4f}"
    for s in SCH:
        for c in ["full", "frozen", "hashfree", "chaosfree", "hashonly", "frozen_chaosfree", "constant", "random", "counterhash"]:
            V[f"npcr_{s}_{c}"] = spct(m(s, c, "npcr_byte")); V[f"uaci_{s}_{c}"] = spct(m(s, c, "uaci"))
        V[f"ent_{s}_full"] = f"{m(s, 'full', 'entropy'):.4f}"; V[f"ent_{s}_chaosfree"] = f"{m(s, 'chaosfree', 'entropy'):.4f}"
        V[f"hdi_{s}"] = mz(f"{hd.loc[s, 'HDI']:.4f}")
        lo, hi = eval(hd.loc[s, "HDI_ci"]) if isinstance(hd.loc[s, "HDI_ci"], str) else hd.loc[s, "HDI_ci"]
        V[f"hdi_ci_{s}"] = f"[{mz(f'{lo:.4f}')}, {mz(f'{hi:.4f}')}]"
    # chaos replacement effect
    dif = [abs(m(s, "full", "npcr_byte") - m(s, "chaosfree", "npcr_byte")) for s in SCH if s not in ("S5", "S9")]
    V["chaos_npcr_maxdiff"] = f"{100 * max(dif):.4f}"
    dent = [abs(m(s, "full", "entropy") - m(s, "chaosfree", "entropy")) for s in SCH]
    V["chaos_ent_maxdiff"] = f"{max(dent):.4f}"
    ii = inter[inter.metric == "npcr_byte"].set_index("scheme"); io = ii.drop(index=["S8"], errors="ignore")
    V["inter_absmax"] = f"{100 * io.interaction.abs().max():.4f}"; V["inter_pholm_min"] = pfmt(io.p_holm.min())
    V["inter_S8"] = mz(f"{100 * ii.loc['S8', 'interaction']:.2f}"); V["inter_S8_p"] = pfmt(ii.loc["S8", "p_holm"])
    # Wu pass rates
    pr = pd.read_csv(T("T_E1_wu_pass_rates.csv"))
    g = lambda s, c, k: float(pr[(pr.scheme == s) & (pr.config == c)][k].iloc[0])
    V["s4_full_uaci_pass"] = pct(g("S4", "full", "uaci_pass"), 1); V["s4_random_uaci_pass"] = pct(g("S4", "random", "uaci_pass"), 1)
    V["s4_uaci_full"] = pct(m("S4", "full", "uaci"), 2)
    # ablation table
    rows = []
    for s in SCH:
        t = tests[(tests.scheme == s) & (tests.metric == "npcr_byte")].iloc[0]
        rows.append([s, spct(m(s, "full", "npcr_byte")), spct(m(s, "frozen", "npcr_byte")), spct(m(s, "hashfree", "npcr_byte")),
                     spct(m(s, "chaosfree", "npcr_byte")), spct(m(s, "hashonly", "npcr_byte")), spct(m(s, "full", "uaci")), spct(m(s, "frozen", "uaci")),
                     mz(f"{hd.loc[s, 'HDI']:.3f}"), ("< 0.001" if t.p_holm < 0.001 else f"{t.p_holm:.3f}")])
    TB["ablation"] = {"header": ["ID", "NPCR full", "NPCR frozen", "NPCR hash removed", "NPCR chaos replaced", "NPCR hash only", "UACI full", "UACI frozen", "HDI", "Holm p"], "rows": rows}
    # key sensitivity
    import glob
    k3 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(R("E3_keysens_*.csv")))], ignore_index=True)
    V["keysens_min"] = pct(k3.npcr_byte.min()); V["keysens_mean_lo"] = pct(k3.groupby("scheme").npcr_byte.mean().min()); V["keysens_mean_hi"] = pct(k3.groupby("scheme").npcr_byte.mean().max())
    # E2 seed variability
    sv = pd.read_csv(T("T_E2_seed_variability.csv"))
    V["e2_sd_full_max"] = f"{100 * sv[sv.config == 'full']['std'].max():.4f}"
    # size sweep
    e4 = pd.read_csv(T("T_E4_size_sweep.csv"))
    for s in SCH:
        r = e4[e4.scheme == s]
        V[f"beta_{s}"] = mz(f"{r.beta.iloc[0]:.2f}")
        big = r[r["size"] == r["size"].max()].iloc[0]
        V[f"e4_frac_{s}_max"] = spct(big.frac_mean); V[f"e4_size_{s}_max"] = str(int(big["size"]))
        V[f"e4_changed_{s}_max"] = f"{big.changed_mean:.1f}"
    # DDG
    dd = {}
    for f in sorted(os.listdir(os.path.join(ROOT, "results"))):
        if f.startswith("E5_ddg_") and f.endswith(".json"):
            dd.update(json.load(open(R(f))))
    rows = []
    for s in SCH:
        if s not in dd:
            continue
        fz = dd[s]["frozen"]["envelope"]; ff = dd[s]["frozen"]["functional"]; fu = dd[s]["full"]["functional"]
        V[f"dens_frozen_{s}"] = f"{fz['density']:.4f}"; V[f"dens_full_{s}"] = f"{fu['density']:.4f}"
        V[f"scc_frozen_{s}"] = str(fz["largest_scc"]); V[f"depth_frozen_{s}"] = str(fz["closure_depth"]); V[f"dens_ffun_{s}"] = f"{ff['density']:.4f}"
        V[f"nodes_{s}"] = str(fz["nodes"])
        rows.append([s, f"{fu['density']:.4f}", f"{ff['density']:.4f}", f"{fz['density']:.4f}", str(fz["out_degree_max"]), str(fz["weak_components"]),
                     str(fz["largest_scc"]), str(fz["diameter_largest_scc"]), f"{fz['spectral_radius_over_n']:.4f}", str(fz["closure_depth"]), f"{fz['closure_density']:.4f}"])
    TB["ddg"] = {"header": ["ID", "Density, full", "Density, frozen", "Envelope density, frozen", "Largest out-degree", "Weak components", "Largest SCC", "Diameter of largest SCC", "Spectral radius / n", "Closure depth", "Closure density"], "rows": rows}
    # Fig 3 influence fractions
    if os.path.exists(R("fig3_influence_fractions.json")):
        f3 = json.load(open(R("fig3_influence_fractions.json")))
        for k, v in f3.items():
            V["f3_" + k] = spct(v)
    # EKR
    e9 = json.load(open(R("E9_ekr.json")))
    V["hmin_S3"] = f"{e9['S3']['total']['Hmin_bits']:.1f}"; V["h0_S3"] = f"{e9['S3']['total']['H0_bits']:.1f}"; V["hsh_S3"] = f"{e9['S3']['total']['H_shannon_bits']:.1f}"
    V["h2_S3"] = f"{e9['S3']['total']['H2_bits']:.1f}"; V["bday_S3"] = f"{e9['S3']['total']['birthday_images_50pct']:.2e}".replace("e+0", " × 10^").replace("e+", " × 10^")
    V["hmin_S6"] = f"{e9['S6']['total']['Hmin_bits']:.1f}"; V["h0_S6"] = f"{e9['S6']['total']['H0_bits']:.1f}"; V["hsh_S6"] = f"{e9['S6']['total']['H_shannon_bits']:.1f}"; V["h2_S6"] = f"{e9['S6']['total']['H2_bits']:.1f}"
    V["h_S4"] = f"{e9['S4']['state_bits_initial_values']:.0f}"; V["h_S4_maps"] = f"{e9['S4']['upper_bits_with_map_selection']:.1f}"
    V["h_S5_per"] = f"{e9['S5']['per_value_bits_upper']:.2f}"; V["h_S5"] = f"{e9['S5']['three_values_bits_upper']:.1f}"
    V["hmin_min"] = V["h_S4"]; V["hmin_max"] = V["hmin_S3"]
    for k in ["x0", "y0", "z0", "w0"]:
        V[f"s6_count_{k}"] = f"{e9['S6']['per_value'][k]['count']:,}"
    for k in ["alpha", "beta"]:
        V[f"s3_count_{k}"] = f"{e9['S3']['per_parameter'][k]['count']:,}"
    claims = {"S3": "203", "S4": "256", "S5": "384", "S6": "249"}
    TB["ekr"] = {"header": ["ID", "Claimed key space (bits)", "Reachable set H0 (bits)", "Shannon H (bits)", "Collision H2 (bits)", "Min-entropy (bits)", "EKR"],
                 "rows": [["S3", "203", V["h0_S3"], V["hsh_S3"], V["h2_S3"], V["hmin_S3"], f"{e9['S3']['total']['Hmin_bits'] / 203:.3f}"],
                          ["S4", "256", f"{V['h_S4']} (≤ {V['h_S4_maps']} with map choice)", "24.0", "24.0", "24.0", f"{24 / 256:.3f}"],
                          ["S5", "384", f"≤ {V['h_S5']}", "–", "–", f"≤ {V['h_S5']}", f"≤ {e9['S5']['three_values_bits_upper'] / 384:.3f}"],
                          ["S6", "249", V["h0_S6"], V["hsh_S6"], V["h2_S6"], V["hmin_S6"], f"{e9['S6']['total']['Hmin_bits'] / 249:.3f}"]]}
    for s in ["S3", "S6"]:
        V[f"ekr_{s}"] = f"{e9[s]['total']['Hmin_bits'] / int(claims[s]):.3f}"
    V["ekr_S4"] = f"{24 / 256:.3f}"
    V["l2_same_half"] = f"{e9['lemma2_couplings']['random_same_half']:.2f}"
    lc = e9["lemma4_permutation_only_counterexample"]; V["l4_npcr_meas"] = pct(lc["npcr_measured"], 2); V["l4_npcr_pred"] = pct(lc["npcr_predicted"], 2)
    # sync
    e13 = json.load(open(R("E13_s3_sync.json")))
    V["sync_n"] = str(e13["n"]); V["sync_any"] = str(e13["any_pair_synchronised"]); V["sync_pct"] = f"{100 * e13['any_pair_synchronised'] / e13['n']:.0f}"
    V["sync_12"] = str(e13["x1_x2"]); V["sync_13"] = str(e13["x1_x3"]); V["sync_23"] = str(e13["x2_x3"])
    # CPA
    e12 = json.load(open(R("E12_s5_cpa.json")))
    for r in e12:
        V[f"cpa_{r['size']}"] = str(r["chosen_plaintexts"]); V[f"cpa_rec_{r['size']}"] = pct(r["recovered_fraction"], 1)
    # entropy source
    e8 = json.load(open(R("E8_entropy.json"))); s8 = pd.read_csv(R("E8_camera_sensitivity.csv"))
    V["cam_red"] = f"{e8['baseline_counts']['red']:,}"; V["cam_green"] = f"{e8['baseline_counts']['green']:,}"; V["cam_coords"] = f"{e8['baseline_counts']['coords']:,}"
    est = e8["baseline_estimates_mod256"]
    V["cam_mcv"] = f"{est['MCV']:.2f}"; V["cam_ttuple"] = f"{est['t-tuple']:.2f}"; V["cam_lag"] = f"{est['Lag']:.2f}"; V["cam_mmcw"] = f"{est['MultiMCW']:.2f}"
    V["cam_marg_raw"] = f"{e8['baseline_marginal_mcv_raw_coords']:.2f}"; V["cam_diff_mcv"] = f"{e8['baseline_diff_mcv']:.2f}"
    V["cam_iid_rejected"] = str(sum(v["reject"] for v in e8["iid_screen"].values()))
    base = s8[s8.variant == "baseline"].iloc[0]
    V["cam_budget"] = f"{base.budget_bits:,.0f}"; V["cam_esc"] = f"{base.budget_bits / 1080618:.2f}"
    V["cam_budget_min"] = f"{s8.budget_bits.min():,.0f}"; V["cam_budget_max"] = f"{s8.budget_bits.max():,.0f}"
    V["cam_esc_max"] = f"{s8.budget_bits.max() / 1080618:.2f}"; V["cam_esc_min"] = f"{s8.budget_bits.min() / 1080618:.2f}"
    big = s8.sort_values("budget_bits").iloc[-1]; V["cam_esc_max_variant"] = big.variant
    V["cam_big_red"] = f"{int(big.red):,}"; V["cam_big_green"] = f"{int(big.green):,}"
    V["cam_n_over1"] = str(int((s8.budget_bits >= 1080618).sum())); V["cam_n_var"] = str(len(s8))
    # NIST multi-sequence
    if os.path.exists(R("E7_nist_multiseq.json")):
        e7 = json.load(open(R("E7_nist_multiseq.json"))); rows = []
        for k, r in e7.items():
            if not r.get("_sequences"):
                rows.append([k, "0", "–", "–", "–"]); continue
            tests_ = {t: x for t, x in r.items() if isinstance(x, dict) and x.get("applicable", 0) > 0}
            pmin = min(x["pass_proportion_min"] for x in tests_.values()); ks = np.nanmin([x["ks_uniformity_p_median"] for x in tests_.values()])
            rows.append([k, str(r["_sequences"]), f"{r['_tests_passed']} of {r['_tests_applicable']}", f"{pmin:.3f}", f"{ks:.4f}" if ks >= 1e-4 else "< 0.0001"])
            key = {"Camera: 11-bit coordinates": "raw11", "Camera: coordinates mod 256": "mod256", "Camera: least significant bit": "lsb",
                   "Camera: sign of change": "sign", "Camera: SHA-512 conditioned": "sha", "SHA-256 counter": "c256", "SHA-512 counter": "c512",
                   "OS CSPRNG": "os", "PCG64": "pcg", "Logistic map (threshold)": "logi"}.get(k)
            if key:
                V[f"nist_{key}"] = f"{r['_tests_passed']} of {r['_tests_applicable']}"
        TB["nist"] = {"header": ["Stream", "Sequences", "Tests passed", "Lowest pass proportion", "Lowest uniformity p (median over sub-tests)"], "rows": rows}
        V["nist_bound"] = f"{(0.99 - 3 * math.sqrt(0.99 * 0.01 / 30)):.4f}"
    # reversibility
    rt = pd.read_csv(R("E10_roundtrip.csv")); rv = json.load(open(R("E10_reversibility.json")))
    s4 = rt[rt.scheme == "S4"]; s6 = rt[rt.scheme == "S6"]
    V["s4_nonint"] = pct(s4.noninteger.mean(), 1); V["s4_oor"] = pct(s4.out_of_range.mean(), 2); V["s4_err8"] = pct(s4.error_rate_after_8bit.mean(), 1)
    V["s4_err8_min"] = pct(s4.error_rate_after_8bit.min(), 1); V["s4_err8_max"] = pct(s4.error_rate_after_8bit.max(), 1)
    V["s6_err"] = pct(s6.pixel_error_rate.mean(), 1); V["s6_amb"] = f"{s6.ambiguous_bits.mean():,.0f}"
    V["s6_amb_pct"] = pct(s6.ambiguous_bits.mean() / (64 * 64 * 8), 1)
    c = rv["S6_collision_8x8"]; V["s6_coll_p"] = str(c["P_value"]); V["s6_coll_q"] = str(c["Q_value"])
    for s_ in ["S1", "S5", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14"]:
        V[f"rt_exact_{s_}"] = str(int(rt[rt.scheme == s_].exact.sum()))
    V["s10_cand_max"] = str(int(rt[rt.scheme == "S10"].ambiguous_bits.max()))
    # controls
    e6 = pd.read_csv(T("T_E6_controls.csv")); n6 = e6[e6.metric == "npcr_byte"].set_index("control")["mean"]
    fixed = n6[[c for c in n6.index if "fixed" in c and ("CTR" in c or "GCM" in c or "ChaCha" in c)]]; fresh = n6[[c for c in n6.index if "fresh" in c]]
    V["ctl_fixed_max"] = spct(fixed.max()); V["ctl_fixed_min"] = spct(fixed.min()); V["ctl_fresh_min"] = pct(fresh.min()); V["ctl_fresh_max"] = pct(fresh.max())
    V["ctl_cbc_fixed"] = spct(n6["AES-CBC (fixed IV)"]); V["ctl_logistic"] = pct(n6["Logistic map (fixed seed)"], 4) if n6["Logistic map (fixed seed)"] > 0.01 else spct(n6["Logistic map (fixed seed)"])
    V["ctl_sha256"] = pct(n6["SHA-256 counter stream"]); V["ctl_perm"] = spct(n6["Fixed permutation"])
    # published tables
    V["s4_uaci_k"] = "16"; V["s4_uaci_p"] = sci(summ["S4_uaci_outside"]["alpha05"]["p"]); V["s4_uaci01_p"] = sci(summ["S4_uaci_outside"]["alpha01"]["p"])
    V["s4_sign_k"] = str(summ["S4_sign_pattern"]["k"]); V["s4_sign_p"] = sci(summ["S4_sign_pattern"]["p_binom_upper"])
    V["s4_npcr_below_p"] = f"{summ['S4_uaci_outside']['npcr_below']['p']:.3f}"
    umax = MT.UACI_MAX; q = 1 - 255 * (umax - 0.501439); V["s6_q_lower"] = pct(q, 1)
    # runtime
    e11 = pd.read_csv(R("E11_runtime.csv")).groupby("scheme").agg(t=("time_s", "median"), mem=("peak_mem_MB", "max"))
    for s in SCH:
        if s not in e11.index: continue
        V[f"time_{s}"] = f"{e11.loc[s, 't']:.2f}"; V[f"mem_{s}"] = f"{e11.loc[s, 'mem']:.1f}"
    # certificates
    certs = json.load(open(R("certificates.json")))
    for st, k in [("Verified", "cert_verified"), ("Conditionally verified", "cert_cond"), ("Contradicted", "cert_contradicted"),
                  ("Insufficient evidence", "cert_insufficient"), ("Not applicable", "cert_na")]:
        V[k] = str(sum(c["status"] == st for c in certs))
    mat = pd.read_csv(T("T_certificate_matrix.csv"), index_col=0)
    short = {"Verified": "V", "Conditionally verified": "CV", "Contradicted": "C", "Insufficient evidence": "IE", "Not applicable": "NA"}
    from hdat.certificates import CERTS
    names = {c[0]: c[1] for c in CERTS}
    TB["certmat"] = {"header": ["Certificate"] + list(mat.columns), "rows": [[names[i]] + [short[x] for x in mat.loc[i]] for i in mat.index]}
    # reproduction matrix
    # ---------------------------------------------------------------- new schemes S7-S10
    e14 = json.load(open(R("E14_new_schemes.json"))); e15 = json.load(open(R("E15_s9_cpa.json")))
    V["ekr_S7_bits"] = "24"; V["s9_h0"] = f"{e9['S9']['map_state']['H0_bits']:.1f}"; V["s9_hmin"] = f"{e9['S9']['map_state']['Hmin_bits']:.1f}"
    V["s10_h0"] = f"{e9['S10']['total_hash_to_state']['H0_bits']:.1f}"; V["s10_hmin"] = f"{e9['S10']['total_hash_to_state']['Hmin_bits']:.1f}"
    V["s10_x1_count"] = f"{e9['S10']['x1']['count']:,}"; V["s10_x1_hmin"] = f"{e9['S10']['x1']['Hmin_bits']:.1f}"
    mp = e14["S9_map"]; V["s9_x_1000"] = f"{mp['x_after']['1000']:.2e}".replace("e-", " × 10^−"); V["s9_x_6000"] = f"{mp['x_after']['6000']:.2e}".replace("e-", " × 10^−")
    V["s9_y_1000"] = f"{mp['y_after']['1000']:.2e}".replace("e-", " × 10^−")
    V["s9_step_x"] = f"{mp['first_step_x1e19_below_1']:,}"; V["s9_step_y"] = f"{mp['first_step_y1e16_below_1']:,}"
    fb = pd.read_csv(R("E14_s9_fallback.csv")); fk = fb[fb.key != "published x0, y0"].copy(); fk["rows_fallback"] = fk.rows_fallback.astype(int); fk["cols_fallback"] = fk.cols_fallback.astype(int)
    fbm = fk.groupby("size")[["rows_fallback", "cols_fallback"]].mean()
    for sz in fbm.index:
        V[f"s9_fbr_{sz}"] = f"{fbm.loc[sz, 'rows_fallback']:.1f}"; V[f"s9_fbc_{sz}"] = f"{fbm.loc[sz, 'cols_fallback']:.1f}"
        V[f"s9_fbr_pct_{sz}"] = f"{100 * fbm.loc[sz, 'rows_fallback'] / sz:.1f}"; V[f"s9_fbc_pct_{sz}"] = f"{100 * fbm.loc[sz, 'cols_fallback'] / sz:.1f}"
    sx = e14["S9_suffix"]; V["s9_suffix_n"] = str(sx["n"]); V["s9_suffix_excess"] = f"{sx['max_excess_over_bound']:.4f}"; V["s9_suffix_r"] = f"{sx['corr_npcr_bound']:.4f}"
    V["s9_suffix_mean"] = pct(sx["mean_npcr"], 2); V["s9_suffix_wu"] = pct(sx["share_above_wu"], 1)
    ch = e14["S10_chain"]; V["s10_chain_n"] = str(ch["n"]); V["s10_chain_min"] = pct(ch["npcr_min"], 2); V["s10_chain_mean"] = pct(ch["npcr_mean"], 2); V["s10_chain_max"] = pct(ch["npcr_max"], 2)
    V["s10_fib_min"] = pct(ch["fibonacci_share_min"], 2); V["s10_distinct_max"] = str(ch["distinct_differences_max"])
    g7 = e14["S7_published"]; V["s7_uaci_fail"] = str(g7["uaci_fail"]); V["s7_npcr_fail"] = str(g7["npcr_fail"])
    V["wu256_npcr"] = pct(g7["wu_256"][0]); V["wu256_lo"] = pct(g7["wu_256"][1][0]); V["wu256_hi"] = pct(g7["wu_256"][1][1])
    V["s7_uaci_p"] = f"{SA.binom_upper(g7['uaci_fail'], 9, 0.05):.1e}".replace("e-0", " × 10^−").replace("e-", " × 10^−")
    g9 = e14["S9_published"]; V["s9_npcr_z"] = f"{g9['npcr_z']:.0f}"; V["s9_uaci_z"] = f"{g9['uaci_z']:,.0f}"
    V["wu2048_npcr"] = pct(g9["wu_2048"][0]); V["wu2048_lo"] = pct(g9["wu_2048"][1][0]); V["wu2048_hi"] = pct(g9["wu_2048"][1][1])
    g8 = e14["S8_published"]; V["s8_pub_ok"] = "inside" if (g8["npcr_pass"] and g8["uaci_pass"]) else "outside"
    for r in e15:
        V[f"cpa9_{r['size']}"] = str(r["chosen_plaintexts"]); V[f"cpa9_rec_{r['size']}"] = pct(r["recovered_fraction"], 1)
    pr8 = pd.read_csv(T("T_E1_wu_pass_rates.csv")); q = pr8[(pr8.scheme == "S8") & (pr8.config == "frozen")].iloc[0]
    V["s8_frozen_uaci_pass"] = pct(q.uaci_pass, 1); V["s8_frozen_npcr_pass"] = pct(q.npcr_pass, 1)
    V["s8_msb_frozen"] = spct(m("S8", "frozen", "msb_dis")); V["s8_msb_full"] = spct(m("S8", "full", "msb_dis"))
    V["s10_msb_frozen"] = spct(m("S10", "frozen", "msb_dis")); V["s9_full_npcr"] = spct(m("S9", "full", "npcr_byte"))
    V["s8_hashfree"] = spct(m("S8", "hashfree", "npcr_byte")); V["s8_fc"] = spct(m("S8", "frozen_chaosfree", "npcr_byte"))
    e19 = json.load(open(R("E19_s11_s14.json")))
    V["s11_hmin"] = f"{e9['S11']['six_offsets']['Hmin_bits']:.1f}"; V["s11_h0"] = f"{e9['S11']['six_offsets']['H0_bits']:.1f}"; V["s11_per_h0"] = f"{e9['S11']['per_offset']['H0_bits']:.1f}"
    V["s11_off_lo"] = f"{e9['S11']['offset_range'][0]:.1e}".replace("e-0", " × 10^−"); V["s11_off_hi"] = f"{e9['S11']['offset_range'][1]:.1e}".replace("e-0", " × 10^−")
    u = e19["S12_u"]; V["s12_u_final"] = f"{min(r['u_final'] for r in u):.1e}".replace("e+", " × 10^"); V["s12_u_step"] = f"{max(r['first_index_u1e8_above_2p53'] for r in u):,}"
    V["s12_flip_after"] = pct(max(r["flip_ones_after"] for r in u), 2); V["s12_n_img"] = str(len(u))
    ar = e19["S13_arnold"]; V["s13_arnold_lost_1"] = f"{ar[0]['labels_lost']:,}"; V["s13_arnold_n"] = f"{ar[0]['pixels']:,}"
    V["s13_periodic_pct"] = pct(e19["S13_logistic"]["share_nonpositive_lyapunov"], 1)
    t4 = e19["S13_table4"]; V["s13_uaci_out"] = str(t4["uaci_outside"]); V["s13_uaci_p"] = f"{t4['p_binom']:.1e}".replace("e-0", " × 10^−").replace("e-", " × 10^−")
    t8 = e19["S9_table8"]; V["s9_t8_out"] = str(t8["uaci_outside"]); V["s9_t8_n"] = str(t8["n"]); V["s9_t8_npcr3sd"] = str(t8["npcr_above_3sd"])
    V["s9_t8_p"] = f"{t8['p_binom']:.1e}".replace("e-0", " × 10^−").replace("e-", " × 10^−")
    V["s14_leak"] = "holds" if e19["S14_channels"]["cR_xor_cG_equals_gray_of_pR_xor_pG_permuted"] else "fails"
    # Theorem 4 test and null cipher
    inv = pd.read_csv(T("T_E16_invariance.csv")).set_index("scheme")
    for sc_ in inv.index:
        V[f"inv_class_{sc_}"] = inv.loc[sc_, "class"]; V[f"inv_range_{sc_}"] = str(int(inv.loc[sc_, "key_range_max"])); V[f"inv_gap_{sc_}"] = f"{inv.loc[sc_, 'generator_gap_max']:.1f}"
    order_ = [x for x in SCH if x in inv.index]; inv = inv.loc[order_]
    pw = inv[inv["class"] == "point-wise"]; pw0 = pw.drop(index=["S13"], errors="ignore"); V["inv_n_point"] = str(len(pw)); V["inv_point_list"] = ", ".join(pw.index)
    V["inv_point_range_max"] = str(int(pw.key_range_max.max())); V["inv_point_gap_max"] = f"{pw0.generator_gap_max.max():.1f}"
    V["inv_s13_gap"] = f"{inv.loc['S13', 'generator_gap_max']:.1f}"; V["inv_s13_equal"] = pct(inv.loc["S13", "generator_equal_share"], 0)
    ch_ = inv[inv["class"] == "chained"]; V["inv_chain_list"] = ", ".join(ch_.index); mx = inv[inv["class"] == "mixing"]; V["inv_mix_list"] = ", ".join(mx.index)
    V["inv_block_list"] = ", ".join(inv[inv["class"] == "block"].index)
    V["inv_n_keys"] = str(int(inv["keys"].iloc[0])); V["inv_n_perts"] = str(int(inv["perts"].iloc[0]))
    nc = pd.read_csv(T("T_E18_null_cipher.csv"))
    for _, r in nc.iterrows():
        tag = ("nk" if r.variant == "no key" else "k") + str(int(r["size"]))
        V[f"nc_npcr_{tag}"] = pct(r.npcr); V[f"nc_uaci_{tag}"] = pct(r.uaci); V[f"nc_ent_{tag}"] = f"{r.entropy:.4f}"; V[f"nc_corr_{tag}"] = f"{r.corr_absmax:.4f}"
        V[f"nc_npass_{tag}"] = pct(r.npcr_pass, 1); V[f"nc_upass_{tag}"] = pct(r.uaci_pass, 1); V[f"nc_n_{tag}"] = str(int(r.n)); V[f"nc_chi2_{tag}"] = f"{r.chi2:.1f}"
    V["nc_exact"] = pct(nc.exact.min(), 0); V["nc_n_total"] = f"{int(nc.n.sum()):,}"
    ksn = summ.get("null_keysens", {})
    if ksn: V["nc_keysens_npcr"] = pct(ksn["npcr"]); V["nc_keysens_uaci"] = pct(ksn["uaci"])
    TB["null"] = {"header": ["Variant", "Side", "Tests", "NPCR (%)", "UACI (%)", "Entropy (bits)", "Largest |r|", "χ²", "NPCR pass (%)", "UACI pass (%)"],
                  "rows": [["No key" if r.variant == "no key" else "Keyed", str(int(r["size"])), str(int(r.n)), pct(r.npcr), pct(r.uaci), f"{r.entropy:.4f}", f"{r.corr_absmax:.4f}", f"{r.chi2:.1f}",
                            pct(r.npcr_pass, 1), pct(r.uaci_pass, 1)] for _, r in nc.sort_values(["variant", "size"], ascending=[False, True]).iterrows()]}
    TB["inv"] = {"header": ["ID", "Class", "Changed bytes, min–max", "Largest range over keys", "Largest gap, chaotic vs PCG64", "NPCR frozen (%)"],
                 "rows": [[sc_, inv.loc[sc_, "class"], f"{int(inv.loc[sc_, 'changed_min']):,}–{int(inv.loc[sc_, 'changed_max']):,}", f"{int(inv.loc[sc_, 'key_range_max']):,}",
                           f"{inv.loc[sc_, 'generator_gap_max']:.1f}", spct(inv.loc[sc_, "npcr_frozen_mean"])] for sc_ in SCH if sc_ in inv.index]}
    TB["ekr"]["rows"] += [["S7", "≈ 266 (2^128 × 10^42)", "24 (hash to Lorenz state)", "24.0", "24.0", "24.0", f"{24 / 266:.3f}"],
                          ["S9", "1140", V["s9_h0"] + " (map state)", f"{e9['S9']['map_state']['H_shannon_bits']:.1f}", f"{e9['S9']['map_state']['H2_bits']:.1f}", V["s9_hmin"], f"{e9['S9']['map_state']['Hmin_bits'] / 1140:.3f}"],
                          ["S11", "base keys", V["s11_h0"] + " (hash offsets)", f"{e9['S11']['six_offsets']['H_shannon_bits']:.1f}", f"{e9['S11']['six_offsets']['H2_bits']:.1f}", V["s11_hmin"], "–"],
                          ["S14", "228 (159 for initial values)", "24 (hash to state)", "24.0", "24.0", "24.0", f"{24 / 159:.3f}"],
                          ["S10", "555", V["s10_h0"] + " (hash to state)", f"{e9['S10']['total_hash_to_state']['H_shannon_bits']:.1f}", f"{e9['S10']['total_hash_to_state']['H2_bits']:.1f}", V["s10_hmin"], f"{e9['S10']['total_hash_to_state']['Hmin_bits'] / 555:.3f}"]]
    pub = {"S1": "99.60", "S2": "99.59–99.62", "S3": "99.6117", "S4": "99.51–99.68", "S5": "99.6056–99.6121", "S6": "99.5960–99.6193", "S7": "99.57–99.63", "S8": "Table S3 (not seen)", "S9": "99.60–99.86", "S10": "Table 9 (not seen)", "S11": "99.61–99.62", "S12": "99.61 (mean)", "S13": "99.60–99.68", "S14": "99.57–99.68"}
    info = {
        "S1": ("Eröz et al. {cryptoswing}", "Partial", "Image-cipher key schedule; bit extraction; cited S-box construction", "Keystream from the RK4 pendulum reference variant seeded by the key"),
        "S2": ("Chai et al. {chai2017}", "Partial", "Eq. (4) mapping digest to initial values is illegible", "Sum of four digest bytes per parameter, scaled by 1/1024"),
        "S3": ("Wu et al. {wu2018}", "Full, two corrections", "Parentheses of the NCA map; DNA operation tables; index typo in Eq. (25)", "NCA normalisation of Gao et al. {gao2006}; isomorphic Z4 arithmetic (Lemma 5)"),
        "S4": ("El Ghouate et al. {elghouate2025}", "Partial", "Optimiser-based map selection; wavelet normalisation", "Fixed logistic, sine and tent maps; orthonormal Haar transform {mallat1989}"),
        "S5": ("Jiang and Yan {jiang2025}", "Full", "Construction of traversal and rule matrices", "Drawn from the channel sequence; 1000-step transient"),
        "S6": ("Zou et al. {zou2026}", "Partial", "Operation-code mapping; fractal sorting matrix; integration step", "Codes 1–6 as AND, OR, XOR, XNOR, NAND, NOR; fixed public permutation; Euler step 0.01"),
        "S7": ("Guesmi et al. {guesmi2016}", "Full", "Lorenz integrator and step; per-image choice of encoding rules", "RK4, step 0.01, 1000-step transient; rules 4 and 5 (those reported for Lena)"),
        "S8": ("Alfarajat et al. {alfarajat2026}", "Full", "Byte encoding of the HMAC fields; split of map samples", "4-byte big-endian fields; first N samples for the permutation, next N for the keystream; nonce fixed"),
        "S9": ("Taqi {taqi2026}", "Partial", "Map of Eq. (2) not chaotic as printed; source of k1–k64; duplicate rule; diffusion indices", "Map as printed; key bytes as k; rejection of duplicates with ordered fill; one forward chain"),
        "S10": ("Sun et al. {sun2026, sun2024pre}", "Partial (preprint)", "Two keystream definitions; integration step; decryption", "z4 and z5 from x4; RK4 step 0.01; search of the 256 values of the pixel sum"),
        "S11": ("Nagarad et al. {nagarad2026}", "Full", "Base-key values; transient", "Base keys from the key; no transient"),
        "S12": ("Arioua et al. {arioua2026}", "Partial", "U-Net mask; normalisation; DNA flip", "Otsu mask; authors’ supplementary normalisation; complement"),
        "S13": ("Mahalakshmi and Nagarajan {mahalakshmi2026}", "Partial", "Algorithm A1; Arnold update; salt and permutation generators", "Stated values; separate output array; seeded generator"),
        "S14": ("Kareem and Pirdawood {kareem2026}", "Full", "None of consequence", "Key fields in the published ranges"),
    }
    TB["repro"] = {"header": ["ID", "Publication", "Reproduction", "Unspecified or ambiguous elements", "Assumption adopted", "Published NPCR (%)", "Reproduced NPCR (%)"],
                   "rows": [[s, info[s][0], info[s][1], info[s][2], info[s][3], pub[s], pct(m(s, "full", "npcr_byte"), 4)] for s in SCH]}
    return {"V": V, "T": TB}


if __name__ == "__main__":
    out = compute()
    os.makedirs(os.path.join(ROOT, "manuscript"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "manuscript", "values.json"), "w"), indent=1, ensure_ascii=False)
    print(len(out["V"]), "values;", ", ".join(out["T"].keys()))
