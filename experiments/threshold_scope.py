"""Scope of the Wu et al. critical values versus the fixed HDAT decision constant.

The Wu et al. NPCR critical value depends on the number of compared units (bytes) and is defined for ONE
ciphertext pair. HDAT uses a fixed screening constant tau = N*(128 x 128, alpha 0.05) for every size, colour
format and aggregate. This script (1) tabulates the unit- and aggregation-specific critical values and
(2) re-decides the HDC and LC screens under them, to show which verdicts depend on the choice.
Outputs: tables/T_wu_critical_values.csv, tables/T_threshold_scope.csv, results/threshold_scope.json
"""
import os, sys, json, glob
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import statistical_analysis as SA
from hdat import ciphers as C
from hdat import inference

WORK = os.environ.get("HDAT_WORKDIR", ROOT); RES = os.path.join(WORK, "results"); TAB = os.path.join(WORK, "tables")
F = 255


def npcr_crit(units, alpha=0.05, n_mean=1):
    """NPCR critical value for `units` compared bytes; n_mean > 1 gives the value for a mean of n independent pairs."""
    mu = F / (F + 1); sd = np.sqrt(F / ((F + 1) ** 2 * units)) / np.sqrt(n_mean)
    return float(mu - stats.norm.ppf(1 - alpha) * sd)


def main():
    tau = inference.load_kb()["thresholds"]["T_tau_npcr"]["value"]
    rows = []
    for m in (16, 64, 128, 256, 512, 1024):
        for fmt, ch in (("grey", 1), ("RGB", 3)):
            for a in (0.05, 0.01, 0.001):
                rows.append(dict(size=m, format=fmt, units=ch * m * m, alpha=a, npcr_single=npcr_crit(ch * m * m, a),
                                 npcr_mean_of_15=npcr_crit(ch * m * m, a, 15), npcr_mean_of_120=npcr_crit(ch * m * m, a, 120)))
    T = pd.DataFrame(rows); T.to_csv(os.path.join(TAB, "T_wu_critical_values.csv"), index=False)
    out = []
    e1 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, "E1_ablation_*.csv")))], ignore_index=True)
    e4 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, "E4_sizes_*.csv")))], ignore_index=True)
    for sc, g in e1[e1.config == "frozen"].groupby("scheme"):
        units = int(128 * 128 * (3 if C.REGISTRY[sc].color else 1)); n = len(g); v = g.npcr_byte.mean()
        out.append(dict(scheme=sc, rule="HDC", statistic="mean frozen NPCR, 128 x 128", value=v, n=n, units=units, fixed_tau=tau,
                        crit_single=npcr_crit(units), crit_mean=npcr_crit(units, 0.05, n),
                        pass_fixed=v >= tau, pass_single=v >= npcr_crit(units), pass_mean=v >= npcr_crit(units, 0.05, n)))
    for sc, g in e4.groupby("scheme"):
        per = pd.DataFrame({sz: dict(v=(d.changed_bytes / d.units).mean(), n=len(d), units=int(d.units.iloc[0])) for sz, d in g.groupby("size")}).T
        ok_f = all(per.v >= tau); ok_s = all(r.v >= npcr_crit(r.units) for _, r in per.iterrows()); ok_m = all(r.v >= npcr_crit(r.units, 0.05, r.n) for _, r in per.iterrows())
        worst = per.v.idxmin()
        out.append(dict(scheme=sc, rule="LC", statistic="per-size mean changed fraction, all sizes", value=float(per.v.min()), n=int(per.n.min()), units=int(per.units[worst]),
                        fixed_tau=tau, crit_single=npcr_crit(int(per.units[worst])), crit_mean=npcr_crit(int(per.units[worst]), 0.05, int(per.n[worst])),
                        pass_fixed=ok_f, pass_single=ok_s, pass_mean=ok_m))
    # reference ciphers of E23 (grey 128 x 128; LC at 64, 128 and 256)
    S = os.path.join(RES, "E23_reference_summary.csv"); W = os.path.join(RES, "E23_reference_size_sweep.csv"); ref = []
    if os.path.exists(S) and os.path.exists(W):
        s23 = pd.read_csv(S); s23 = s23[s23.L1_intrinsic_diffusion.notna()]; t23 = pd.read_csv(os.path.join(RES, "E23_reference_tests.csv")); w23 = pd.read_csv(W)
        for _, r in s23.iterrows():
            n = int((t23.cipher == r.cipher).sum()); v = r.npcr_frozen; u = 128 * 128
            ref.append(dict(scheme=r.cipher.split()[0], rule="HDC", value=v, label=int(r.L1_intrinsic_diffusion), pass_fixed=v >= tau, pass_single=v >= npcr_crit(u), pass_mean=v >= npcr_crit(u, 0.05, n)))
            per = w23[w23.cipher == r.cipher].groupby("size").changed_fraction.agg(["mean", "size"])
            ref.append(dict(scheme=r.cipher.split()[0], rule="LC", value=float(per["mean"].min()), label=int(r.L1_intrinsic_diffusion), pass_fixed=bool((per["mean"] >= tau).all()),
                            pass_single=all(per.loc[z, "mean"] >= npcr_crit(z * z) for z in per.index), pass_mean=all(per.loc[z, "mean"] >= npcr_crit(z * z, 0.05, int(per.loc[z, "size"])) for z in per.index)))
        R = pd.DataFrame(ref); R.to_csv(os.path.join(TAB, "T_threshold_scope_reference.csv"), index=False)
        acc = {f"{rule}_{k}": int(((g[k]) == (g.label == 1)).sum()) for rule, g in R.groupby("rule") for k in ("pass_fixed", "pass_single", "pass_mean")}
    O = pd.DataFrame(out); O.to_csv(os.path.join(TAB, "T_threshold_scope.csv"), index=False)
    ch = O[(O.pass_fixed != O.pass_single) | (O.pass_fixed != O.pass_mean)]
    res = {"tau": tau, "n_decisions": int(len(O)), "changed_single": int((O.pass_fixed != O.pass_single).sum()), "changed_mean": int((O.pass_fixed != O.pass_mean).sum()),
           "reference_correct_of_19": acc if ref else None, "changed": ch[["scheme", "rule", "value", "fixed_tau", "crit_single", "crit_mean", "pass_fixed", "pass_single", "pass_mean"]].to_dict("records")}
    json.dump(res, open(os.path.join(RES, "threshold_scope.json"), "w"), indent=1, default=float)
    print(json.dumps(res, indent=1, default=float))
    print(O[["scheme", "rule", "value", "crit_single", "crit_mean", "pass_fixed", "pass_single", "pass_mean"]].to_string())


if __name__ == "__main__":
    main()
