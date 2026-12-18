"""Collect the scheme-specific mechanism and attack evidence of E10, E12, E15 and E19 into one uniform file.

Mechanism experiments are cryptanalytic and therefore target named schemes; this script only states which
scheme each stored result belongs to. Writes results/mechanisms.json as {scheme: {fact: value}} with a
provenance entry per fact. The inference engine reads this file without knowing which experiment produced it.
"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")


def load(f):
    p = os.path.join(RES, f)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    m = {}
    def put(sc, fact, value, src):
        d = m.setdefault(sc, {"_provenance": {}}); d[fact] = value; d["_provenance"][fact] = src
    e10 = load("E10_reversibility.json") or {}
    if e10.get("S6_collision_8x8"):
        put("S6", "collision_exhibited", True, "E10_reversibility.json: S6_collision_8x8 (frozen digest, 8 x 8)")
    for f, sc, label in (("E12_s5_cpa.json", "S5", "chosen-plaintext attack (E12)"), ("E15_s9_cpa.json", "S9", "chosen-plaintext attack (E15)")):
        r = load(f)
        if r:
            put(sc, "attack_recovered_fraction", float(min(e["recovered_fraction"] for e in r)), f + ": minimum over sizes")
            put(sc, "attack_chosen_plaintexts_max", int(max(e["chosen_plaintexts"] for e in r)), f)
            put(sc, "attack_name", label, f)
    e19 = load("E19_s11_s14.json") or {}
    ar = e19.get("S13_arnold")
    if ar:
        lost = int(max(r["labels_lost"] for r in ar))
        put("S13", "printed_step_noninjective", lost > 0, "E19_s11_s14.json: S13_arnold (labels lost by the in-place update)")
        put("S13", "printed_step_labels_lost", lost, "E19_s11_s14.json: S13_arnold")
    ch = e19.get("S14_channels")
    if ch is not None:
        put("S14", "ciphertext_only_relation", bool(ch.get("cR_xor_cG_equals_gray_of_pR_xor_pG_permuted")), "E19_s11_s14.json: S14_channels")
    json.dump(m, open(os.path.join(RES, "mechanisms.json"), "w"), indent=1)
    print(json.dumps(m, indent=1)[:1500])


if __name__ == "__main__":
    main()
