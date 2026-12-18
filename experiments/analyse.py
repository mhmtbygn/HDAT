"""Aggregate HDAT experiment outputs into summary tables and statistics (E12)."""
import sys, os, glob, json
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import metrics as MT
from hdat import statistical_analysis as SA

WORK = os.environ.get("HDAT_WORKDIR", ROOT)
RES = os.path.join(WORK, "results"); TAB = os.path.join(WORK, "tables"); os.makedirs(TAB, exist_ok=True)
METRICS = ["npcr_byte", "npcr_pixel", "uaci", "bhd", "msb_dis"]


def _cat(pattern):
    fs = sorted(glob.glob(os.path.join(RES, pattern)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def describe(df, keys, cols, group="image"):
    rows = []
    for k, g in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        for c in cols:
            if c not in g or g[c].isna().all():
                continue
            s = SA.summary(g[c].dropna())
            lo, hi = SA.hierarchical_bootstrap_ci(g[c].values, g[group].values if group in g else np.arange(len(g)), n_boot=1000)
            rows.append(dict(zip(keys, k), metric=c, **s, ci_lo=lo, ci_hi=hi))
    return pd.DataFrame(rows)


# structural classes of Theorem 4, assigned from the published structure of each scheme (not from the measurements)
CLASS = {"S1": "mixing", "S8": "mixing", "S2": "chained", "S3": "chained", "S6": "chained", "S9": "chained", "S10": "chained", "S4": "block",
         "S5": "point-wise", "S7": "point-wise", "S11": "point-wise", "S12": "point-wise", "S13": "point-wise", "S14": "point-wise"}


def e16_table():
    e16 = _cat("E16_invariance_*.csv")
    if not len(e16):
        return None
    rows = []
    for sc, g in e16.groupby("scheme", sort=False):
        ch = g[g.config == "frozen"].pivot_table(index="pert", columns="key", values="changed"); pc = g[g.config == "frozen_chaosfree"].pivot_table(index="pert", columns="key", values="changed")
        rk = ch.max(axis=1) - ch.min(axis=1); rg = (ch.mean(axis=1) - pc.mean(axis=1)).abs()
        rows.append(dict(scheme=sc, units=int(g.units.iloc[0]), perts=len(ch), keys=ch.shape[1], changed_min=int(ch.values.min()), changed_max=int(ch.values.max()),
                         key_range_max=int(rk.max()), key_invariant_share=float((rk == 0).mean()), generator_gap_max=float(rg.max()),
                         generator_equal_share=float((rg == 0).mean()), npcr_frozen_mean=float(g[g.config == "frozen"].npcr_byte.mean()),
                         npcr_pcg_mean=float(g[g.config == "frozen_chaosfree"].npcr_byte.mean()), **{"class": CLASS.get(sc, "?")}))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(TAB, "T_E16_invariance.csv"), index=False)
    return t


def main():
    out = {}
    nstar, (ulo, uhi) = SA.wu_critical(128, 128, 0.05)
    out["wu_128_alpha05"] = {"npcr_star": nstar, "uaci_lo": ulo, "uaci_hi": uhi}

    # ------------------------------------------------------------- E1 ablation
    e1 = _cat("E1_ablation_*.csv")
    if len(e1):
        d1 = describe(e1, ["scheme", "config"], METRICS + ["entropy", "corr_h", "time_s"])
        d1.to_csv(os.path.join(TAB, "T_E1_ablation_summary.csv"), index=False)
        img = e1.groupby(["scheme", "config", "image"])[METRICS].mean().reset_index()
        tests, hdis, inter = [], [], []
        for sc, g in img.groupby("scheme"):
            piv = {c: g[g.config == c].set_index("image") for c in g.config.unique()}
            if "full" in piv and "frozen" in piv:
                common = piv["full"].index.intersection(piv["frozen"].index)
                f, z = piv["full"].loc[common], piv["frozen"].loc[common]
                hn, hu, h = MT.hdi(f.npcr_byte.values, z.npcr_byte.values, f.uaci.values, z.uaci.values)
                hdis.append(dict(scheme=sc, n_images=len(common), HDI_N=float(hn.mean()), HDI_U=float(hu.mean()), HDI=float(h.mean()),
                                 HDI_ci=SA.hierarchical_bootstrap_ci(h, np.arange(len(h)), n_boot=1000),
                                 npcr_full=float(f.npcr_byte.mean()), npcr_frozen=float(z.npcr_byte.mean()),
                                 uaci_full=float(f.uaci.mean()), uaci_frozen=float(z.uaci.mean())))
                for m in ["npcr_byte", "uaci"]:
                    d = (f[m] - z[m]).values; obs, p = SA.paired_permutation_test(d, n_perm=20000)
                    tests.append(dict(scheme=sc, contrast="full - frozen", metric=m, mean_diff=obs, p_perm=p, cohen_dz=SA.cohen_dz(d),
                                      cliffs_delta=SA.cliffs_delta(f[m].values, z[m].values), n_images=len(d)))
            need = ["full", "chaosfree", "frozen", "frozen_chaosfree"]
            if all(c in piv for c in need):
                common = piv["full"].index
                for c in need:
                    common = common.intersection(piv[c].index)
                for m in ["npcr_byte", "uaci"]:
                    I = ((piv["full"].loc[common, m] - piv["chaosfree"].loc[common, m]) - (piv["frozen"].loc[common, m] - piv["frozen_chaosfree"].loc[common, m])).values
                    obs, p = SA.paired_permutation_test(I, n_perm=20000)
                    inter.append(dict(scheme=sc, metric=m, interaction=obs, p_perm=p, chaos_effect_full=float((piv["full"].loc[common, m] - piv["chaosfree"].loc[common, m]).mean()),
                                      chaos_effect_frozen=float((piv["frozen"].loc[common, m] - piv["frozen_chaosfree"].loc[common, m]).mean()), n_images=len(I)))
        if tests:
            t = pd.DataFrame(tests); t["p_holm"] = SA.holm(t.p_perm.values); t.to_csv(os.path.join(TAB, "T_E1_full_vs_frozen_tests.csv"), index=False)
        if inter:
            t = pd.DataFrame(inter); t["p_holm"] = SA.holm(t.p_perm.values); t.to_csv(os.path.join(TAB, "T_E1_hash_x_chaos_interaction.csv"), index=False)
        pd.DataFrame(hdis).to_csv(os.path.join(TAB, "T_HDI.csv"), index=False); out["HDI"] = hdis
        # pass rates against the Wu et al. criteria (128 x 128)
        pr = []
        for (sc, cf), g in e1.groupby(["scheme", "config"]):
            k_n = int((g.npcr_byte >= nstar).sum()); k_u = int(((g.uaci >= ulo) & (g.uaci <= uhi)).sum()); n = len(g)
            pr.append(dict(scheme=sc, config=cf, n=n, npcr_pass=k_n / n, uaci_pass=k_u / n,
                           p_uaci_fail_excess=SA.binom_upper(n - k_u, n, 0.05), p_npcr_fail_excess=SA.binom_upper(n - k_n, n, 0.05)))
        pd.DataFrame(pr).to_csv(os.path.join(TAB, "T_E1_wu_pass_rates.csv"), index=False)

    # ------------------------------------------------------------- E2, E3
    e2 = _cat("E2_perturbations_*.csv")
    if len(e2):
        e2["image"] = e2["seed"]
        describe(e2, ["scheme", "config"], ["npcr_byte", "uaci", "bhd"], group="seed").to_csv(os.path.join(TAB, "T_E2_perturbations.csv"), index=False)
        sv = e2.groupby(["scheme", "config", "seed"]).npcr_byte.mean().groupby(["scheme", "config"]).agg(["mean", "std", "min", "max"]).reset_index()
        sv.to_csv(os.path.join(TAB, "T_E2_seed_variability.csv"), index=False)
    e3 = _cat("E3_keysens_*.csv")
    if len(e3):
        e3["image"] = e3["key"]
        describe(e3, ["scheme"], ["npcr_byte", "uaci", "bhd"], group="key").to_csv(os.path.join(TAB, "T_E3_key_sensitivity.csv"), index=False)

    # ------------------------------------------------------------- E4 size sweep and diffusion exponent
    e4 = _cat("E4_sizes_*.csv")
    if len(e4):
        rows = []
        for sc, g in e4.groupby("scheme"):
            m = g.groupby("size").agg(units=("units", "first"), changed=("changed_bytes", "mean"), cmax=("changed_bytes", "max"),
                                      cmin=("changed_bytes", "min"), t=("time_s", "mean")).reset_index()
            beta, c = MT.diffusion_exponent(m.units.values, np.maximum(m.changed.values, 0.5))
            for _, r in m.iterrows():
                rows.append(dict(scheme=sc, size=int(r["size"]), units=int(r.units), changed_mean=r.changed, changed_min=r.cmin, changed_max=r.cmax,
                                 frac_mean=r.changed / r.units, idi_max=r.cmax / r.units, idi_min=r.cmin / r.units, time_s=r.t, beta=beta))
        t = pd.DataFrame(rows); t.to_csv(os.path.join(TAB, "T_E4_size_sweep.csv"), index=False)
        out["beta"] = t.groupby("scheme").beta.first().to_dict()

    # ------------------------------------------------------------- E6 controls
    e6 = _cat("E6_controls.csv")
    if len(e6):
        describe(e6, ["control"], ["npcr_byte", "uaci", "bhd", "entropy", "corr_h"]).to_csv(os.path.join(TAB, "T_E6_controls.csv"), index=False)

    e16_table()
    # ------------------------------------------------------------- E18 counter-hash null cipher
    e18 = _cat("E18_null_cipher.csv")
    if len(e18):
        g = e18.groupby(["variant", "size"]).agg(n=("npcr_byte", "size"), npcr=("npcr_byte", "mean"), npcr_sd=("npcr_byte", "std"), uaci=("uaci", "mean"), uaci_sd=("uaci", "std"),
                                                 entropy=("entropy", "mean"), entropy_min=("entropy", "min"), corr_h=("corr_h", "mean"), corr_absmax=("corr_h", lambda v: float(np.abs(v).max())),
                                                 chi2=("chi2", "mean"), npcr_pass=("npcr_pass", "mean"), uaci_pass=("uaci_pass", "mean"), exact=("exact_decryption", "mean")).reset_index()
        g.to_csv(os.path.join(TAB, "T_E18_null_cipher.csv"), index=False)
        ks = _cat("E18_null_cipher_keysens.csv")
        out["null_keysens"] = {"npcr": float(ks.npcr_byte.mean()), "uaci": float(ks.uaci.mean()), "n": len(ks)} if len(ks) else {}

    # ------------------------------------------------------------- S4 published-table sign pattern (unconditional)
    out["S4_sign_pattern"] = {"k": 18, "n": 24, "p_cell": 1 / 8, "p_binom_upper": SA.binom_upper(18, 24, 1 / 8),
                              "note": "pattern (-,+,-) counted over all 24 published rows; prior selection of 14 rows withdrawn"}
    out["S4_uaci_outside"] = {"alpha05": {"k": 16, "n": 24, "p": SA.binom_upper(16, 24, 0.05)}, "alpha01": {"k": 15, "n": 24, "p": SA.binom_upper(15, 24, 0.01)},
                              "npcr_below": {"k": 3, "n": 24, "p": SA.binom_upper(3, 24, 0.05)}}
    json.dump(out, open(os.path.join(RES, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k != "HDI"}, indent=1, default=float)[:1500])
    return out


if __name__ == "__main__":
    main()
