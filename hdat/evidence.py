"""Evidence extraction: turn stored experiment outputs and transcribed publication facts into named facts.

The scheme set is discovered from the stored outputs and from the fact files; no scheme identifier is
listed here. Every fact carries its provenance (file and computation). Missing evidence is simply absent,
so that the inference engine can return Insufficient evidence instead of a default verdict.
"""
import json, os, glob
import numpy as np, pandas as pd

KB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb")


def _json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def _csv(p):
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def _path(obj, dotted):
    for k in dotted.split("."):
        if obj is None:
            return None
        obj = obj.get(k) if isinstance(obj, dict) else None
    return obj


def publication_facts(root):
    """Transcribed facts: hdat/kb/publication_facts.json plus any plugins/*.facts.json."""
    facts = {k: v for k, v in (_json(os.path.join(KB, "publication_facts.json")) or {}).items() if not k.startswith("_")}
    from hdat import ciphers as C
    folder = os.environ.get("HDAT_PLUGINS", os.path.join(os.path.dirname(KB), "..", "plugins"))
    for f in sorted(set(glob.glob(os.path.join(folder, "*.facts.json")))):
        facts.update({k: v for k, v in json.load(open(f)).items() if not k.startswith("_")})
    return facts


def implementation_facts():
    """Facts read from the scheme implementations (hdat.ciphers.SCHEMES, plugins included)."""
    from hdat import ciphers as C
    return {nm: {"has_plaintext_derivation": bool(getattr(cls, "has_plaintext_hash", True)),
                 "decryption_reimplemented_in_code": cls.decrypt is not None} for nm, cls in C.REGISTRY.items()}


def wu_tests(values):
    """Published (size, NPCR, UACI) rows against size-specific Wu et al. criteria (alpha = 0.05)."""
    from hdat import statistical_analysis as SA
    out, zs = 0, []
    for v in values:
        m = int(v["size"]); _, (lo, hi) = SA.wu_critical(m, m)
        u = v["uaci"] / 100.0
        out += int(not (lo <= u <= hi))
        zs += [abs(SA.wu_z(m, m, v["npcr"] / 100.0, "npcr")), abs(SA.wu_z(m, m, u, "uaci"))]
    return out, len(values), (max(zs) if zs else None)


def collect(root):
    R = lambda f: os.path.join(root, "results", f)
    T = lambda f: os.path.join(root, "tables", f)
    F, P = {}, {}

    def put(sc, k, v, src):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return
        F.setdefault(sc, {})[k] = v; P.setdefault(sc, {})[k] = src

    pub = publication_facts(root)
    for sc, d in implementation_facts().items():
        put(sc, "has_plaintext_derivation", d["has_plaintext_derivation"], "implementation: Scheme.has_plaintext_hash")
    # ---------------------------------------------------------------- differential ablation (E1)
    hdi = _csv(T("T_HDI.csv"))
    for _, r in hdi.iterrows():
        for k, c in (("full_npcr_mean", "npcr_full"), ("frozen_npcr_mean", "npcr_frozen"), ("full_uaci_mean", "uaci_full"), ("frozen_uaci_mean", "uaci_frozen"), ("hdi", "HDI")):
            put(r.scheme, k, float(r[c]), "tables/T_HDI.csv (E1, image means)")
    pr = _csv(T("T_E1_wu_pass_rates.csv"))
    for _, r in pr[pr.config == "full"].iterrows() if len(pr) else []:
        put(r.scheme, "reimpl_full_fail_p", float(min(r.p_uaci_fail_excess, r.p_npcr_fail_excess)), "tables/T_E1_wu_pass_rates.csv (full configuration)")
    # ---------------------------------------------------------------- size sweep (E4)
    e4 = _csv(T("T_E4_size_sweep.csv"))
    for sc, g in e4.groupby("scheme") if len(e4) else []:
        put(sc, "lc_min_size_mean", float(g.frac_mean.min()), "tables/T_E4_size_sweep.csv: min over sizes of the per-size mean changed fraction")
        put(sc, "lc_min_single", float(g.idi_min.min()), "tables/T_E4_size_sweep.csv: min over single perturbations (sensitivity variant)")
        put(sc, "lc_sizes", "-".join(str(int(s)) for s in sorted(g["size"].unique())), "tables/T_E4_size_sweep.csv")
        put(sc, "beta", float(g.beta.iloc[0]), "tables/T_E4_size_sweep.csv")
    # ---------------------------------------------------------------- dependency graphs (E5)
    for f in sorted(glob.glob(R("E5_ddg_*.json"))):
        for sc, d in json.load(open(f)).items():
            put(sc, "gdc_envelope_density", float(d["frozen"]["envelope"]["density"]), os.path.basename(f) + ": frozen envelope")
            put(sc, "gdc_closure_depth", d["frozen"]["envelope"].get("closure_depth"), os.path.basename(f))
            put(sc, "gdc_full_density", float(d["full"]["functional"]["density"]), os.path.basename(f) + ": full functional")
    # ---------------------------------------------------------------- generator replacement (E20)
    eac = _csv(T("T_E20_eac.csv"))
    for sc, g in eac.groupby("scheme") if len(eac) else []:
        put(sc, "eac_noninferior_all", bool(g.noninferior.all()), "tables/T_E20_eac.csv: one-sided non-inferiority of PCG64, Holm")
        put(sc, "eac_superior_any", bool(g.superior.any()), "tables/T_E20_eac.csv: one-sided superiority of the chaotic generator, Holm")
        put(sc, "eac_superior_metrics", ", ".join(g.metric[g.superior]) or "none", "tables/T_E20_eac.csv")
        put(sc, "eac_unresolved_metrics", ", ".join(g.metric[~g.superior & ~g.noninferior]) or "none", "tables/T_E20_eac.csv")
    nist = _json(R("E7_nist_multiseq.json")) or {}
    # ---------------------------------------------------------------- round trips (E10)
    rt = _csv(R("E10_roundtrip.csv"))
    if len(rt):
        if "condition" not in rt:
            rt["condition"] = "as_described"
        for sc, g in rt.groupby("scheme"):
            put(sc, "decryption_reimplemented", True, "results/E10_roundtrip.csv")
            first = g[g.condition.isin(["as_described", "printed_in_place_arnold"])]
            put(sc, "roundtrip_exact_fraction", float(first.exact.mean()), "results/E10_roundtrip.csv: as described or printed")
            put(sc, "roundtrip_n", int(len(first)), "results/E10_roundtrip.csv")
            c = g[g.condition == "corrected_no_side_information"]
            if len(c): put(sc, "roundtrip_exact_fraction_corrected", float(c.exact.mean()), "results/E10_roundtrip.csv: corrected step, no side information")
            c = g[g.condition == "corrected_true_side_information"]
            if len(c): put(sc, "roundtrip_exact_fraction_side_information", float(c.exact.mean()), "results/E10_roundtrip.csv: corrected step, true side information")
            if "exact_after_8bit" in g and g.exact_after_8bit.notna().any():
                put(sc, "stored_format_exact_fraction", float(g.exact_after_8bit.astype(float).mean()), "results/E10_roundtrip.csv: 8-bit storage")
                put(sc, "stored_format_error_rate", float(g.error_rate_after_8bit.mean()), "results/E10_roundtrip.csv")
    # ---------------------------------------------------------------- mechanism and attack evidence
    for sc, d in (_json(R("mechanisms.json")) or {}).items():
        for k, v in d.items():
            if not k.startswith("_"):
                put(sc, k, v, "results/mechanisms.json: " + d["_provenance"].get(k, ""))
    # ---------------------------------------------------------------- transcribed publication facts
    e9 = {"E9": _json(R("E9_ekr.json")) or {}, "E9b": _json(R("E9b_state_bounds.json")) or {}}
    for sc, d in pub.items():
        src = "publication facts (hdat/kb or plugins)"
        put(sc, "reconstruction_level", d.get("reconstruction_level"), src)
        put(sc, "numerical_agreement", d.get("numerical_agreement"), src)
        put(sc, "reconstruction_note", d.get("reconstruction_note"), src)
        kc = d.get("key_space_claim")
        put(sc, "key_space_claimed", kc is not None, src)
        # three claim states: absent (no key space stated), underspecified (a claim without a size), measurable (a size in bits)
        put(sc, "key_space_claim_state", "absent" if kc is None else ("underspecified" if kc.get("bits") is None else "measurable"), src)
        put(sc, "key_space_note", d.get("key_space_note", ""), src)
        if kc: put(sc, "key_space_claim_statement", kc.get("statement", ""), src)
        if kc:
            put(sc, "key_space_claim_bits", kc.get("bits"), src); put(sc, "key_space_claim_variable", kc.get("variable"), src)
        sb = d.get("state_bound")
        if sb:
            f, key = sb["source"].split(":", 1); val = _path(e9.get(f), key)
            put(sc, "state_bound_bits", None if val is None else float(val), "results/%s %s" % ({"E9": "E9_ekr.json", "E9b": "E9b_state_bounds.json"}[f], key))
            for k in ("kind", "variable", "covers_claim", "reason"):
                put(sc, "state_bound_" + k, sb[k], src)
            if val is None:
                put(sc, "state_bound_summary", "the bound file named in the facts is not present in this output root", src)
            else:
                put(sc, "state_bound_summary", "the available %s (%.1f bits) concerns the %s and does not bound the claimed variable" % (sb["kind"], float(val), sb["variable"])
                    if not sb["covers_claim"] else "the %s (%.1f bits) does not fall below the claim" % (sb["kind"], float(val)), src)
        else:
            put(sc, "state_bound_summary", "no bound on the reachable state was computed", src)
        if d.get("physical_entropy_source"):
            put(sc, "physical_entropy_source", True, src); s = d["physical_source_streams"]
            put(sc, "raw_tests_passed", nist.get(s["raw"], {}).get("_tests_passed"), "results/E7_nist_multiseq.json: " + s["raw"])
            put(sc, "raw_tests_applicable", nist.get(s["raw"], {}).get("_tests_applicable"), "results/E7_nist_multiseq.json")
            put(sc, "conditioned_tests_passed", nist.get(s["conditioned"], {}).get("_tests_passed"), "results/E7_nist_multiseq.json: " + s["conditioned"])
            put(sc, "conditioned_tests_applicable", nist.get(s["conditioned"], {}).get("_tests_applicable"), "results/E7_nist_multiseq.json")
            put(sc, "entropy_estimator_note", d.get("entropy_estimator_note", ""), src)
        spec = d.get("specification", {})
        put(sc, "source_code_bitexact", bool(spec.get("source_code_bitexact", False)), src)
        put(sc, "n_missing_or_inconsistent", len(spec.get("missing_or_inconsistent", [])), src)
        put(sc, "missing_or_inconsistent", "; ".join(spec.get("missing_or_inconsistent", [])) or "none", src)
        put(sc, "n_assumed", len(spec.get("assumed", [])), src)
        put(sc, "assumed", "; ".join(spec.get("assumed", [])) or "none", src)
        # published statistics, tested against size-specific Wu criteria
        k_out, n, zmax = wu_tests(d.get("published_values", []))
        for c in d.get("published_counts", []):
            k_out += int(c["uaci_outside"]); n += int(c["n"])
        if n:
            from hdat import statistical_analysis as SA
            put(sc, "published_uaci_outside", k_out, src + " (size-specific Wu intervals)"); put(sc, "published_n", n, src)
            put(sc, "published_excess_failure_p", SA.binom_upper(k_out, n, 0.05), "binomial upper tail, alpha = 0.05")
        if zmax is not None:
            put(sc, "published_max_abs_z", float(zmax), "Wu et al. standardised distance, size-specific")
        ab = d.get("published_ablation")
        if ab:
            n_lv = 256; umax = n_lv / (2.0 * (n_lv - 1)); q = 1 - (umax - ab["uaci"] / 100.0) * (n_lv - 1)
            put(sc, "published_required_msb_disagreement", float(q), "Lemma 2, Eq. (4), from the published ablation")
            put(sc, "published_ablation_uaci", float(ab["uaci"]), src)
        put(sc, "reading_dependent_statistics", bool(d.get("reading_dependent_statistics", False)), src)
        put(sc, "reading_note", d.get("reading_note", ""), src)
        dec = d.get("decryption", {})
        put(sc, "unspecified_information", dec.get("unspecified_information"), src)
        put(sc, "components_bijective", dec.get("components_bijective"), src)
        put(sc, "threat_conditions", d.get("threat_conditions", "no threat model stated"), src)
        put(sc, "publication", d.get("publication"), src)
    # only schemes with stored experimental evidence in this output root are audited
    keep = [sc for sc, f in F.items() if any(k in f for k in ("frozen_npcr_mean", "lc_min_size_mean", "gdc_envelope_density"))]
    return {sc: F[sc] for sc in keep}, {sc: P.get(sc, {}) for sc in keep}
