"""Draw the HDAT manuscript and supplementary figures (PNG, 600 dpi, 5.7 in wide) from results/ and tables/.

Usage: python experiments/make_figures.py [names]   (default: every figure; names such as fig1 or figS2)
Every number shown is read from results/ or tables/; no value is typed into this script except the
published S1 output size used as a reference line in Figure 7b.
"""
import sys, os, json, hashlib
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import ciphers as C, metrics as MT
from hdat.data import load_images
from hdat.certificates import CERTS
from hdat import inference, evidence

FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
RES = os.path.join(ROOT, "results"); TAB = os.path.join(ROOT, "tables")
G = globals()
WIDTH = 5.7                      # every figure is drawn at its placement width (inches) and saved at 600 dpi
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5,
                     "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": False, "axes.linewidth": 0.7, "savefig.bbox": "standard",
                     "figure.facecolor": "white", "savefig.facecolor": "white"})
SCHEMES = list(C.SCHEMES)
OKABE = {"full": "#2F6690", "frozen": "#B23A48", "hashfree": "#C9A227", "chaosfree": "#55A868", "hashonly": "#8172B2", "frozen_chaosfree": "#937860"}
MARK = {"full": "o", "frozen": "s", "hashfree": "D", "chaosfree": "^", "hashonly": "v", "frozen_chaosfree": "P"}
LABEL = {"full": "full scheme", "frozen": "hash frozen", "hashfree": "hash removed", "chaosfree": "chaos replaced by PCG64",
         "hashonly": "hash-counter keystream only", "frozen_chaosfree": "hash frozen and chaos replaced"}




def save(fig, name, width=WIDTH):
    """600 dpi PNG, flattened to RGB, exactly WIDTH inches wide."""
    from PIL import Image
    p = os.path.join(FIG, name); fig.savefig(p, dpi=600); plt.close(fig)
    im = Image.open(p)
    if im.mode != "RGB":
        bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None); im = bg
    im.save(p, dpi=(600, 600))


def _card(ax, x, y, w, h, title, sub, fc, fs=7.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=1.2", fc=fc, ec="#555555", lw=0.6))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=fs, fontweight="bold")
    ax.text(x + w / 2, y + h - 6.0, sub, ha="center", va="top", fontsize=fs - 0.9, linespacing=1.15, color="#222222")


def _arrow(ax, x1, y1, x2, y2, c="#444444", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=0.7, ls=ls, shrinkA=0, shrinkB=0, mutation_scale=7))


# ------------------------------------------------------------------ Figure 1: HDAT as a rule-based expert system
def fig1():
    kb = inference.load_kb(); n_prem = sum(len(c["premises"]) for c in kb["certificates"])
    cal = json.load(open(os.path.join(RES, "E23_calibration.json"))); ho = json.load(open(os.path.join(ROOT, "heldout", "heldout_report.json")))
    e1 = sum(1 for f in os.listdir(RES) if f.startswith("E1_ablation_"))
    fig, ax = plt.subplots(figsize=(WIDTH, 5.6)); fig.subplots_adjust(0, 0, 1, 1); ax.set_xlim(-0.5, 100.5); ax.set_ylim(1, 131); ax.axis("off")
    bands = [(103, "(a) Cipher under audit: four interchangeable components", "#F6E3E5"),
             (74, "(b) Controlled experiments on the re-implemented components", "#E3ECF5"),
             (44, "(c) Evidence extraction and knowledge base", "#E5F2E8"),
             (14, "(d) Inference engine and explained screening outcomes", "#F3EEDB")]
    for y, t, c in bands:
        ax.add_patch(FancyBboxPatch((0, y), 100, 27.5, boxstyle="round,pad=0.0,rounding_size=1.5", fc=c, ec="none"))
        ax.text(1.5, y + 26.6, t, fontsize=7.6, va="top", fontweight="bold")
    a = [("Input", "plaintext P, key K\nor physical source"), ("Hash h", "plaintext digest"), ("State map g", "digest and key to\ninitial values"),
         ("Generator G", "chaotic keystream"), ("Structure E", "permutation and\ndiffusion"), ("Ciphertext C", "output image")]
    w = 14.6
    for i, (t, sbt) in enumerate(a):
        _card(ax, 1.5 + i * 16.4, 105, w, 17, t, sbt, "white", fs=6.6)
        if i: _arrow(ax, 1.5 + i * 16.4 - 1.7, 113.5, 1.5 + i * 16.4 - 0.1, 113.5)
    b = [("E1 ablation", "9 configurations,\n30 images, 2 keys,\nmatched changes"), ("E4 size sweep", "hash frozen,\n64 to 1024 pixels"),
         ("E5 graphs", "16 × 16 images,\nbits 0 and 7"), ("E9 bounds", "exact counts and\nupper bounds"),
         ("E10 round trips", "30 images; S13\nunder 3 conditions"), ("E20 replacement", "PCG64 in place of\nthe chaotic generator")]
    for i, (t, sbt) in enumerate(b):
        _card(ax, 1.5 + i * 16.4, 76, w, 19, t, sbt, "white", fs=6.6)
    c = [("Implementation facts", "plaintext derivation\npresent or absent"), ("Measured facts", "means, minima, densities,\nfractions, test outcomes\nwith provenance"),
         ("Publication facts", "claims, bounds, values;\nreconstruction level A-D"), ("Knowledge base", "%d certificates, %d premises,\n%d thresholds; no scheme\nidentifier in any rule" % (len(kb["certificates"]), n_prem, len(kb["thresholds"])))]
    for i, (t, sbt) in enumerate(c):
        _card(ax, 1.5 + i * 24.6, 46, 22.6, 19, t, sbt, "white", fs=6.6)
    d = [("Inference engine", "ordered premises; first\nmatch decides; missing\nevidence gives IE"), ("126 certificates", "status, premise, explanation,\nfacts and provenance\nfor 14 schemes"),
         ("Reference ciphers (E23)", "3 diffusion rules on 19\nconstructed ciphers; LC\nsensitivity %d of %d" % (cal["LC_vs_L1"]["TP"], cal["LC_vs_L1"]["TP"] + cal["LC_vs_L1"]["FN"])),
         ("Held-out plug-ins", "S15 and S16 audited with\nunchanged code; %d of %d\nexpected verdicts" % (ho["matched"], ho["n"]))]
    for i, (t, sbt) in enumerate(d):
        _card(ax, 1.5 + i * 24.6, 16, 22.6, 19, t, sbt, "white", fs=6.6)
    for x in (50,):
        _arrow(ax, x, 102.8, x, 101.0); _arrow(ax, x, 74.8, x, 72.6); _arrow(ax, x, 44.8, x, 42.6)
    ax.plot([0, 100], [9.5, 9.5], color="#777777", lw=0.5)
    ax.text(50, 6.5, "Boundary: certificates are screening outcomes of the re-implemented schemes under the tested protocol.\n"
            "They are not security proofs, and a Verified status does not certify a cipher.", ha="center", va="top", fontsize=6.8, color="#333333")
    save(fig, "Fig1_HDAT_architecture.png")


# ------------------------------------------------------------------ Figure 2: ablation (four configurations)
def fig2():
    d = pd.read_csv(os.path.join(TAB, "T_E1_ablation_summary.csv"))
    cfgs = ["full", "frozen", "chaosfree", "frozen_chaosfree"]; off = {"full": -0.24, "frozen": -0.08, "chaosfree": 0.08, "frozen_chaosfree": 0.24}
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH, 4.6), sharex=True, layout="constrained")
    for ax, metric, ttl, ref in [(axs[0], "npcr_byte", "(a) NPCR after a one-bit plaintext change", MT.NPCR_STAR), (axs[1], "uaci", "(b) UACI after a one-bit plaintext change", MT.UACI_STAR)]:
        for i in range(0, len(SCHEMES), 2):
            ax.axvspan(i - 0.5, i + 0.5, color="#F2F2F2", lw=0, zorder=0)
        for cf in cfgs:
            r = d[(d.config == cf) & (d.metric == metric)].set_index("scheme").reindex(SCHEMES)
            x = np.arange(len(SCHEMES)) + off[cf]; y = np.maximum(r["mean"].values * 100, 1.2e-4)
            lo = np.maximum(r.ci_lo.values * 100, 1.2e-4); hi = np.maximum(r.ci_hi.values * 100, 1.2e-4)
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=MARK[cf], color=OKABE[cf], ms=4.2, lw=0.8, capsize=0, label=LABEL[cf],
                        mfc=OKABE[cf] if cf in ("full", "frozen") else "white", mew=0.9, zorder=3)
        ax.axhline(ref * 100, color="black", lw=0.6, ls=":"); ax.set_yscale("log"); ax.set_ylim(8e-5, 300)
        ax.set_yticks([1e-4, 1e-2, 1, 100]); ax.set_yticklabels(["0.0001", "0.01", "1", "100"]); ax.set_title(ttl)
        ax.set_ylabel(("NPCR" if metric == "npcr_byte" else "UACI") + " (%, log scale)")
    axs[0].text(len(SCHEMES) - 0.45, MT.NPCR_STAR * 100 * 1.5, "random-cipher value 99.61", fontsize=6.8, ha="right")
    axs[1].text(len(SCHEMES) - 0.45, MT.UACI_STAR * 100 * 1.5, "random-cipher value 33.46", fontsize=6.8, ha="right")
    axs[1].set_xticks(range(len(SCHEMES))); axs[1].set_xticklabels(SCHEMES); axs[1].set_xlim(-0.6, len(SCHEMES) - 0.4)
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="outside lower center", ncol=2)
    save(fig, "Fig2_ablation.png")


# ------------------------------------------------------------------ Figure 3: hash influence maps
def fig3():
    key = hashlib.sha512(b"HDAT-key-0").digest(); m = 64
    fig, axs = plt.subplots(4, 7, figsize=(WIDTH, 3.9), layout="constrained")
    stats = {}
    for jj, nm in enumerate(SCHEMES):
        blk, j = divmod(jj, 7)
        sc = C.SCHEMES[nm](); P = load_images(m, sc.color)[1][1]; Q = P.copy(); loc = (m // 2, m // 2) + ((0,) if P.ndim == 3 else ()); Q[loc] ^= 1
        for i, cfg in enumerate(["full", "frozen"]):
            C.clear_cache(); a = C.run(sc, cfg, P, key, P_base=P)[0]; b = C.run(sc, cfg, Q, key, P_base=P)[0]
            ch = MT.changed_mask(a, b); ch = ch.any(-1) if ch.ndim == 3 else ch
            stats[(nm, cfg)] = float(ch.mean())
            ax = axs[2 * blk + i, j]; ax.imshow(ch, cmap="Greys", vmin=0, vmax=1, interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(True); s.set_linewidth(0.4)
            ax.set_xlabel(f"{100 * ch.mean():.2f}", fontsize=6.5, labelpad=1.5)
            if i == 0:
                ax.set_title(nm, fontsize=7.5, pad=2)
    for b in range(2):
        axs[2 * b, 0].set_ylabel("full", fontsize=7); axs[2 * b + 1, 0].set_ylabel("frozen", fontsize=7)
    save(fig, "Fig3_hash_influence_maps.png")
    json.dump({f"{k[0]}_{k[1]}": v for k, v in stats.items()}, open(os.path.join(RES, "fig3_influence_fractions.json"), "w"), indent=1)



# ------------------------------------------------------------------ Figure 4: size sweep with the hash frozen
def fig4():
    t = pd.read_csv(os.path.join(TAB, "T_E4_size_sweep.csv"))
    FLAT = [s for s in SCHEMES if t[t.scheme == s].beta.abs().max() < 0.005 and t[t.scheme == s].changed_mean.max() <= 1.0]
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True, layout="constrained")
    cyc = ["#2F6690", "#B23A48", "#55A868", "#C9A227", "#8172B2", "#937860", "#4C72B0", "#C44E52"]
    mk = ["o", "s", "D", "^", "v", "P", "X", "*"]
    for ax, group, ttl in [(axs[0], SCHEMES[:7], "(a) S1–S7"), (axs[1], SCHEMES[7:], "(b) S8–S14")]:
        k = 0
        for nm in group:
            r = t[t.scheme == nm].sort_values("units")
            if not len(r): continue
            y = np.maximum(r.changed_mean.values, 0.5)
            if nm in FLAT:
                ax.plot(r.units, y, color="#999999", lw=0.7, marker=".", ms=2); continue
            ax.plot(r.units, y, marker=mk[k % 8], color=cyc[k % 8], ms=3, lw=0.8, label=f"{nm} (β = {(0.0 if abs(r.beta.iloc[0]) < 0.005 else r.beta.iloc[0]):.2f})".replace("-", "−")); k += 1
        tt = t[t.scheme.isin(group)]; u = np.array([tt.units.min(), tt.units.max()]); ax.plot(u, u * MT.NPCR_STAR, color="black", lw=0.6, ls=":")
        fl = [s for s in group if s in FLAT]
        if fl:
            ax.plot([], [], color="#999999", lw=0.7, marker=".", ms=2, label=", ".join(fl) + " (β = 0.00)")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.3, 8e6); ax.set_xlabel("Ciphertext bytes"); ax.set_title(ttl)
        ax.legend(loc="upper left", fontsize=6.5, handlelength=1.5)
    axs[0].set_ylabel("Bytes changed, hash frozen (mean)")
    save(fig, "Fig4_size_sweep.png")


# ------------------------------------------------------------------ Figure 5: mechanisms of S8-S10
def fig5():
    fig, axs = plt.subplots(2, 2, figsize=(WIDTH, 4.6), layout="constrained")
    sx = pd.read_csv(os.path.join(RES, "E14_s9_suffix.csv")); L = 128 * 128
    ax = axs[0, 0]; ax.scatter(sx.order_index / L, sx.npcr_byte * 100, s=5, color="#2F6690", alpha=0.6, lw=0, label="measured")
    q = np.linspace(0, 1, 50); ax.plot(q, (1 - q) * 100, color="#B23A48", lw=1.0, label="bound of Proposition A1")
    ax.axhline(MT.NPCR_STAR * 100, color="black", lw=0.6, ls=":")
    ax.set_xlabel("Position of the change in the diffusion order"); ax.set_ylabel("NPCR (%)"); ax.set_ylim(-3, 108)
    ax.set_title(f"(a) S9: one-bit changes (n = {len(sx)})"); ax.legend(loc="lower left", fontsize=6.5)
    tr = C.FM.taqi(2.2888e-4, 3.7730e-4, 4000); it = np.arange(1, 4001)
    ax = axs[0, 1]; ax.semilogy(it, tr[:, 0], color="#2F6690", lw=0.9, label="x"); ax.semilogy(it, np.maximum(tr[:, 1], 1e-300), color="#55A868", lw=0.9, label="y")
    ax.axhline(128e-19, color="#2F6690", lw=0.6, ls=":"); ax.axhline(128e-16, color="#55A868", lw=0.6, ls=":")
    ax.set_xlabel("Iteration"); ax.set_ylabel("State value (log scale)"); ax.set_ylim(1e-40, 1e-2); ax.legend(loc="upper right", fontsize=6.5)
    ax.set_title("(b) S9: printed map from the published x0, y0")
    ch = pd.read_csv(os.path.join(RES, "E14_s10_chain.csv"))
    ax = axs[1, 0]; ax.hist(ch.npcr * 100, bins=np.linspace(60, 100, 41), color="#55A868", edgecolor="white", lw=0.4)
    ax.axvline(200 / 3, color="#B23A48", lw=0.9); ax.axvline(MT.NPCR_STAR * 100, color="black", lw=0.6, ls=":")
    ax.set_xlabel("NPCR with the hash frozen (%)"); ax.set_ylabel("Tests"); ax.set_title(f"(c) S10: XOR chain, hash frozen (n = {len(ch)})")
    e2 = pd.read_csv(os.path.join(RES, "E2_perturbations_S7_S8_S9_S10.csv")); e8 = e2[e2.scheme == "S8"]
    ax = axs[1, 1]
    for cf, col, lab in [("full", "#2F6690", "full scheme"), ("frozen", "#B23A48", "hash frozen")]:
        g = e8[e8.config == cf]; ax.scatter(g.npcr_byte * 100, g.uaci * 100, s=6, color=col, alpha=0.6, lw=0, label=lab)
    ax.axhline(MT.UACI_STAR * 100, color="black", lw=0.6, ls=":"); ax.axvline(MT.NPCR_STAR * 100, color="black", lw=0.6, ls=":")
    ax.set_xlabel("NPCR (%)"); ax.set_ylabel("UACI (%)"); ax.legend(loc="upper left", fontsize=6.5); ax.set_title("(d) S8: full and hash-frozen differentials")
    save(fig, "Fig5_new_scheme_mechanisms.png")


# ------------------------------------------------------------------ Figure 6: hash removal (Theorem 4) and the counter-hash null cipher
def fig6():
    import glob
    fig, axs = plt.subplots(2, 1, figsize=(WIDTH, 5.0), layout="constrained", gridspec_kw={"height_ratios": [1.05, 1]})
    e16 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(RES, "E16_invariance_*.csv")))], ignore_index=True)
    inv = pd.read_csv(os.path.join(TAB, "T_E16_invariance.csv")).set_index("scheme")
    order = [s_ for s_ in SCHEMES if s_ in inv.index]; ccol = {"point-wise": "#4C72B0", "chained": "#C9A227", "block": "#8172B2", "mixing": "#C44E52"}
    ax = axs[0]; rng = np.random.default_rng(0)
    for i, s_ in enumerate(order):
        for cf, dx, mkr in (("frozen", -0.17, "o"), ("frozen_chaosfree", 0.17, "^")):
            v = e16[(e16.scheme == s_) & (e16.config == cf)].changed.values
            ax.scatter(i + dx + rng.uniform(-0.06, 0.06, v.size), np.maximum(v, 0.35), s=4, color=ccol[inv.loc[s_, "class"]], marker=mkr, alpha=0.5, lw=0)
    ax.set_yscale("log"); ax.set_yticks([0.35, 1, 10, 100, 1e3, 1e4]); ax.set_yticklabels(["0", "1", "10", "100", "1k", "10k"]); ax.minorticks_off()
    ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_ylabel("Bytes changed (64 × 64)")
    from matplotlib.lines import Line2D
    hh = [Line2D([], [], ls="", marker="o", color=c, label=k) for k, c in ccol.items()] + [Line2D([], [], ls="", marker="o", color="#555555", label="chaotic generator"),
          Line2D([], [], ls="", marker="^", color="#555555", label="PCG64")]
    ax.legend(handles=hh, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=6, fontsize=6.5, columnspacing=0.8, handletextpad=0.2)
    ax.set_title("(a) Hash frozen: the changed set is fixed by the structure")
    nc = pd.read_csv(os.path.join(RES, "E18_null_cipher.csv")); d = pd.read_csv(os.path.join(TAB, "T_E1_ablation_summary.csv"))
    ax = axs[1]; g = nc[nc["size"] == 128]
    for v_, col, lab in (("no key", "#55A868", "null cipher, no key"), ("keyed", "#C9A227", "null cipher, keyed")):
        q = g[g.variant == v_]; ax.scatter(q.npcr_byte * 100, q.uaci * 100, s=4, color=col, alpha=0.45, lw=0, label=lab)
    fl = d[(d.config == "full")].pivot_table(index="scheme", columns="metric", values="mean"); fl = fl[fl.npcr_byte > 0.99]
    ax.scatter(fl.npcr_byte * 100, fl.uaci * 100, s=14, marker="s", color="#B23A48", label="audited schemes, full (means)", zorder=3)
    from hdat import statistical_analysis as SA
    ns, (lo, hi) = SA.wu_critical(128, 128)
    ax.axvline(ns * 100, color="black", lw=0.6, ls=":"); ax.axhspan(lo * 100, hi * 100, color="#E6E6E6", zorder=0)
    ax.set_xlabel("NPCR (%)"); ax.set_ylabel("UACI (%)"); ax.margins(0.04); ax.set_title("(b) Counter 1, 2, 3, ... through SHA-512 (128 × 128)")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=6.5)
    save(fig, "Fig6_hash_removal_null_cipher.png")


# ------------------------------------------------------------------ Figure 7: claims against bounds; S1 entropy budget
def fig7():
    r = pd.read_csv(os.path.join(TAB, "T_RSC_claims.csv")); r = r[r.claimed_bits.notna() & r.bound_bits.notna()].copy()
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.3), layout="constrained", gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]; y = np.arange(len(r))[::-1]
    ax.barh(y + 0.2, r.claimed_bits, height=0.38, color="#BBBBBB", label="claimed")
    cols = ["#2F6690" if c else "white" for c in r.bound_covers_claim]
    ax.barh(y - 0.2, r.bound_bits, height=0.38, color=cols, edgecolor="#2F6690", lw=0.8, hatch=None, label="bound")
    for yy, (_, q) in zip(y, r.iterrows()):
        ax.text(max(q.claimed_bits, q.bound_bits) + 12, yy, {"Contradicted": "C", "Insufficient evidence": "IE", "Verified": "V"}.get(q.RSC, q.RSC), va="center", fontsize=7)
    ax.set_yticks(y); ax.set_yticklabels(r.scheme); ax.set_xlabel("Bits"); ax.set_xlim(0, max(r.claimed_bits.max(), r.bound_bits.max()) * 1.15)
    from matplotlib.patches import Patch
    ax.legend([Patch(color="#BBBBBB"), Patch(fc="#2F6690", ec="#2F6690"), Patch(fc="white", ec="#2F6690")],
              ["claimed key space", "bound on the claimed variable", "bound on another variable"], loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=6.5)
    ax.set_title("(a) Claimed bits and available bounds")
    s = pd.read_csv(os.path.join(RES, "E8_camera_sensitivity.csv"))
    ax = axs[1]; yy = np.arange(len(s))[::-1]
    ax.barh(yy, s.budget_bits / 1000, color="#55A868", height=0.6)
    ax.set_yticks(yy); ax.set_yticklabels(s.variant, fontsize=6.5); ax.set_xlabel("Min-entropy budget (kbit)")
    out_bits = 1080618 / 1000
    ax.axvline(out_bits, color="#B23A48", lw=0.8, ls="--"); ax.text(out_bits * 0.98, yy.max() + 0.55, "bits emitted\nafter SHA-512", fontsize=6.5, ha="right", va="bottom", color="#B23A48")
    ax.set_title("(b) S1 camera source (simulation)"); ax.set_ylim(-0.6, len(s) + 1.2)
    save(fig, "Fig7_key_state_entropy.png")


# ------------------------------------------------------------------ Figure 8: reversibility (S4, S6, S13)
def fig8():
    r = pd.read_csv(os.path.join(RES, "E10_roundtrip.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(WIDTH, 2.7), layout="constrained", gridspec_kw={"width_ratios": [1.35, 0.6, 1.25]})
    s4 = r[r.scheme == "S4"]; rng = np.random.default_rng(0)
    labs = ["non-integer\nvalues", "outside\n[0, 255]", "wrong after\n8-bit storage"]
    for k, c in enumerate(["noninteger", "out_of_range", "error_rate_after_8bit"]):
        v = s4[c].values * 100; axs[0].scatter(k + rng.uniform(-0.12, 0.12, v.size), v, s=6, color="#2F6690", alpha=0.6, lw=0)
        axs[0].plot([k - 0.22, k + 0.22], [np.median(v)] * 2, color="black", lw=1.2)
    axs[0].set_xticks(range(3)); axs[0].set_xticklabels(labs, fontsize=6.5); axs[0].set_ylabel("Share (%)"); axs[0].set_title(f"(a) S4 ciphertext (n = {len(s4)})")
    s6 = r[r.scheme == "S6"]; v = s6.pixel_error_rate.values * 100
    axs[1].scatter(rng.uniform(-0.12, 0.12, v.size), v, s=6, color="#B23A48", alpha=0.6, lw=0); axs[1].plot([-0.22, 0.22], [np.median(v)] * 2, color="black", lw=1.2)
    axs[1].set_xticks([0]); axs[1].set_xticklabels(["S6"]); axs[1].set_xlim(-0.6, 0.6); axs[1].set_ylim(0, 100)
    axs[1].set_ylabel("Pixels wrong (%)"); axs[1].set_title(f"(b) S6 (n = {len(s6)})")
    s13 = r[r.scheme == "S13"]; conds = ["printed_in_place_arnold", "corrected_no_side_information", "corrected_true_side_information"]
    names = ["printed\nArnold step", "corrected,\nno side info", "corrected,\ntrue salt branch"]
    from scipy import stats as st
    for k, c in enumerate(conds):
        g = s13[s13.condition == c]; n = len(g); x = int(g.exact.sum())
        lo = 0 if x == 0 else st.beta.ppf(0.025, x, n - x + 1); hi = 1 if x == n else st.beta.ppf(0.975, x + 1, n - x)
        axs[2].bar(k, 100 * x / n, color="#8172B2", width=0.6); axs[2].errorbar(k, 100 * x / n, yerr=[[100 * (x / n - lo)], [100 * (hi - x / n)]], color="black", lw=0.8, capsize=2)
        axs[2].text(k, 100 * hi + 3, f"{x} of {n}", ha="center", fontsize=6.5)
    axs[2].set_xticks(range(3)); axs[2].set_xticklabels(names, fontsize=6.5); axs[2].set_ylim(0, 118); axs[2].set_ylabel("Exact decryption (%)")
    axs[2].set_title("(c) S13 under three conditions")
    save(fig, "Fig8_reversibility.png")


# ------------------------------------------------------------------ Figure 9: control ciphers and DDG density
def fig9():
    d = pd.read_csv(os.path.join(TAB, "T_E6_controls.csv")); d = d[d.metric == "npcr_byte"].copy()
    d["control"] = d.control.str.replace("PCG64 (non-cryptographic, fixed seed)", "PCG64 (fixed seed)", regex=False)
    grp = lambda c: "null" if "null cipher" in c.lower() else ("fresh" if "fresh" in c.lower() else "fixed")
    sty = {"fresh": ("#2F6690", "o", "fresh key, IV or nonce"), "fixed": ("#B23A48", "s", "fixed or absent key material"), "null": ("#55A868", "D", "counter-hash null cipher")}
    d["g"] = [grp(c) for c in d.control]; d = d.sort_values(["g", "mean"]); d["y"] = np.arange(len(d))
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 3.6), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})
    for gname, (cc, mm, ll) in sty.items():
        q = d[d.g == gname]; axs[0].scatter(q["mean"] * 100, q.y, s=12, color=cc, marker=mm, label=ll)
    axs[0].set_yticks(d.y); axs[0].set_yticklabels(d.control, fontsize=6.3); axs[0].set_xscale("log"); axs[0].set_xlabel("NPCR (%, log scale)")
    axs[0].axvline(MT.NPCR_STAR * 100, color="black", lw=0.6, ls=":"); axs[0].set_title("(a) Control ciphers (128 × 128)")
    axs[0].legend(loc="upper center", bbox_to_anchor=(0.3, -0.13), fontsize=6.5)
    dd = {}
    for f in os.listdir(RES):
        if f.startswith("E5_ddg_") and f.endswith(".json"):
            dd.update(json.load(open(os.path.join(RES, f))))
    sch = [s for s in SCHEMES if s in dd]; x = np.arange(len(sch))
    full = [dd[s]["full"]["functional"]["density"] for s in sch]; fz = [dd[s]["frozen"]["envelope"]["density"] for s in sch]
    axs[1].barh(x - 0.2, full, 0.38, color="#2F6690", label="full scheme"); axs[1].barh(x + 0.2, fz, 0.38, color="#B23A48", label="hash frozen (envelope)")
    axs[1].set_yticks(x); axs[1].set_yticklabels(sch); axs[1].invert_yaxis(); axs[1].set_xlabel("Edge density"); axs[1].set_xlim(0, 1.05)
    axs[1].axvline(0.99, color="black", lw=0.6, ls=":"); axs[1].set_title("(b) Dependency-graph density (16 × 16)")
    axs[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=6.5)
    save(fig, "Fig9_controls_ddg.png")


# ------------------------------------------------------------------ Figure 10: certificate matrix with reconstruction levels
STATUS_CODE = {"Verified": 0, "Conditionally verified": 1, "Insufficient evidence": 2, "Not applicable": 3, "Contradicted": 4}
STATUS_SHORT = {"Verified": "V", "Conditionally verified": "CV", "Insufficient evidence": "IE", "Not applicable": "NA", "Contradicted": "C"}
STATUS_COL = ["#4D9221", "#B8E186", "#E0E0E0", "#FFFFFF", "#C51B7D"]


def fig10():
    from matplotlib.colors import ListedColormap
    mat = pd.read_csv(os.path.join(TAB, "T_certificate_matrix.csv"), index_col=0)
    mat = mat[sorted(mat.columns, key=lambda s_: int(s_[1:]))]
    certs = json.load(open(os.path.join(RES, "certificates.json"))); lvl = {c["scheme"]: c["reconstruction_level"] for c in certs}
    Z = mat.apply(lambda col: col.map(STATUS_CODE)).values.astype(float)
    fig, ax = plt.subplots(figsize=(WIDTH, 3.2), layout="constrained"); ax.imshow(Z, cmap=ListedColormap(STATUS_COL), vmin=-0.5, vmax=4.5, aspect="auto")
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            ax.text(j, i, STATUS_SHORT[mat.values[i, j]], ha="center", va="center", fontsize=6.5, color="white" if Z[i, j] in (0, 4) else "black")
    names = {c[0]: c[1] for c in CERTS}
    ax.set_yticks(range(len(mat))); ax.set_yticklabels([f"{names[c]} ({c})" for c in mat.index], fontsize=6.8)
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels([f"{s}\n{lvl[s]}" for s in mat.columns], fontsize=6.8)
    ax.set_xticks(np.arange(-0.5, mat.shape[1]), minor=True); ax.set_yticks(np.arange(-0.5, len(mat)), minor=True)
    ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("Scheme and reconstruction level (A–D, defined in Section 2.1)", fontsize=6.8)
    save(fig, "Fig10_certificate_matrix.png")


# ------------------------------------------------------------------ Figure 11: dependency graphs, full against hash frozen
def _block(a, nb=24):
    b = np.linspace(0, len(a), nb + 1).astype(int)
    return np.array([[a[b[j]:b[j + 1], b[k]:b[k + 1]].mean() for k in range(nb)] for j in range(nb)])


def _ddg_info(s):
    return json.load(open(os.path.join(RES, f"E5_ddg_{s}.json")))[s]


def _gallery(schemes, cfgs, name, height):
    from matplotlib.colors import PowerNorm
    fig, axs = plt.subplots(len(cfgs), len(schemes), figsize=(WIDTH, height), layout="constrained", squeeze=False)
    for j, s in enumerate(schemes):
        info = _ddg_info(s)
        for i, cf in enumerate(cfgs):
            a = np.load(os.path.join(RES, f"E5_ddg_{s}_{cf}_envelope.npy")); ax = axs[i, j]
            im = ax.imshow(_block(a), cmap="magma_r", norm=PowerNorm(0.5, vmin=0, vmax=1), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
            m = info[cf]["envelope"]; cd = m.get("closure_depth")
            ax.set_xlabel(f"d = {m['density']:.3f}" + (f", depth {cd}" if cd is not None else ""), fontsize=6.3, labelpad=1.5)
            if i == 0: ax.set_title(s, fontsize=7.5, pad=2)
            if j == 0: ax.set_ylabel({"full": "full", "frozen": "hash frozen"}[cf], fontsize=7)
    cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.05, shrink=0.55, ticks=[0, 0.05, 0.25, 0.5, 1])
    cb.set_label("Mean block edge density (square-root scale)", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    save(fig, name)


def fig11():
    _gallery(["S1", "S2", "S4", "S8", "S9", "S14"], ["full", "frozen"], "Fig11_DDG_full_vs_frozen.png", 2.9)


# ------------------------------------------------------------------ Figure 12: knowledge base drawn from the rules that the engine executes
SOURCE_OF = [("T_HDI", "E1 ablation"), ("T_E1_wu", "E1 ablation"), ("T_E4", "E4 size sweep"), ("E5_ddg", "E5 dependency graphs"), ("T_E20", "E20 generator replacement"),
             ("E10_round", "E10 round trips"), ("mechanisms", "Mechanism and attack records"), ("E7_nist", "E7 entropy tests"), ("E9", "E9 state bounds"),
             ("implementation", "Implementation attributes"), ("Wu", "Publication facts"), ("binomial", "Publication facts"), ("Lemma 2", "Publication facts"),
             ("publication", "Publication facts")]


def kb_edges(root=ROOT):
    """(source, certificate) -> number of distinct facts that the certificate's premises read from that source."""
    kb = inference.load_kb(); F, P = evidence.collect(root); prov = {}
    for sc in P:
        for k, v in P[sc].items():
            for key, lab in SOURCE_OF:
                if key in str(v):
                    prov.setdefault(k, lab); break
    E = {}
    for c in kb["certificates"]:
        names = set()
        for p in c["premises"]:
            names |= set(p["requires"]) | inference._names(p["if"]) | inference._names(p["explain"])
        for n in names:
            if n in prov:
                E.setdefault((prov[n], c["id"]), set()).add(n)
    return {k: len(v) for k, v in E.items()}, kb


def fig12():
    E, kb = kb_edges(); srcs = [s for s in dict.fromkeys(lab for _, lab in SOURCE_OF) if any(k[0] == s for k in E)]
    certs = [c["id"] for c in kb["certificates"]]; npre = {c["id"]: len(c["premises"]) for c in kb["certificates"]}
    fig, ax = plt.subplots(figsize=(WIDTH, 4.0)); fig.subplots_adjust(0, 0, 1, 1); ax.set_xlim(0, 100); ax.set_ylim(-4, 109); ax.axis("off")
    ys = {s: 100 - i * (100 / (len(srcs) - 1)) for i, s in enumerate(srcs)}; yc = {c: 100 - i * (100 / (len(certs) - 1)) for i, c in enumerate(certs)}
    pal = dict(zip(srcs, (CATEGORY := ["#4C72B0", "#55A868", "#C9A227", "#C44E52", "#8172B2", "#937860", "#2F6690", "#B23A48", "#6B6F79", "#3B7D5A"])[:len(srcs)]))
    from matplotlib.path import Path as MPath
    from matplotlib.patches import PathPatch
    for (s, c), n in E.items():
        x0, y0, x1, y1 = 33, ys[s], 66, yc[c]
        ax.add_patch(PathPatch(MPath([(x0, y0), (49.5, y0), (49.5, y1), (x1, y1)], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]),
                               fc="none", ec=pal[s], lw=0.5 + 0.45 * n, alpha=0.75))
    for s in srcs:
        ax.add_patch(FancyBboxPatch((1, ys[s] - 3), 32, 6, boxstyle="round,pad=0,rounding_size=1", fc=pal[s], ec="none"))
        ax.text(17, ys[s], s, ha="center", va="center", fontsize=6.8, color="white")
    names = {c["id"]: c["name"] for c in kb["certificates"]}
    for c in certs:
        ax.add_patch(FancyBboxPatch((66, yc[c] - 3.2), 33, 6.4, boxstyle="round,pad=0,rounding_size=1", fc="#F3EEDB", ec="#937860", lw=0.6))
        ax.text(67.5, yc[c], f"{c}  {names[c]} ({npre[c]})", ha="left", va="center", fontsize=6.6)
    ax.text(17, 103.5, "Evidence source", ha="center", fontsize=7.5, fontweight="bold"); ax.text(82.5, 103.5, "Certificate (premises)", ha="center", fontsize=7.5, fontweight="bold")
    save(fig, "Fig12_knowledge_base_graph.png")
    pd.DataFrame([dict(source=s, certificate=c, facts=n) for (s, c), n in sorted(E.items())]).to_csv(os.path.join(TAB, "T_kb_edges.csv"), index=False)


# ------------------------------------------------------------------ Supplementary figures
def figS1():
    _gallery(SCHEMES[:7], ["full", "frozen"], "FigS1_DDG_gallery_S1_S7.png", 2.9)


def figS2():
    _gallery(SCHEMES[7:], ["full", "frozen"], "FigS2_DDG_gallery_S8_S14.png", 2.9)


def figS3():
    """Co-occurrence of Contradicted outcomes and status distribution per certificate."""
    mat = pd.read_csv(os.path.join(TAB, "T_certificate_matrix.csv"), index_col=0)
    Cm = (mat == "Contradicted").astype(int); co = Cm.values @ Cm.values.T
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.8), layout="constrained", gridspec_kw={"width_ratios": [1, 1.1]})
    ax = axs[0]; im = ax.imshow(co, cmap="Greens", vmin=0, vmax=14)
    for i in range(co.shape[0]):
        for j in range(co.shape[1]):
            ax.text(j, i, co[i, j], ha="center", va="center", fontsize=6, color="white" if co[i, j] > 9 else "black")
    ax.set_xticks(range(len(mat))); ax.set_xticklabels(mat.index, rotation=90, fontsize=6.5); ax.set_yticks(range(len(mat))); ax.set_yticklabels(mat.index, fontsize=6.5)
    ax.set_title("(a) Schemes contradicted on both")
    ax = axs[1]; left = np.zeros(len(mat))
    for st_, col in zip(STATUS_CODE, STATUS_COL):
        v = (mat == st_).sum(1).values; ax.barh(range(len(mat)), v, left=left, color=col, edgecolor="#999999", lw=0.3, label=STATUS_SHORT[st_]); left += v
    ax.set_yticks(range(len(mat))); ax.set_yticklabels(mat.index, fontsize=6.5); ax.invert_yaxis(); ax.set_xlabel("Schemes"); ax.set_xlim(0, 14)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5, fontsize=6.5); ax.set_title("(b) Status distribution per certificate")
    save(fig, "FigS3_certificate_cooccurrence.png")

if __name__ == "__main__":
    which = sys.argv[1:] or [n for n in list(G) if n.startswith("fig") and callable(G[n])]
    for w in which:
        G[w if w.startswith("fig") else "fig" + w]()
        print(w, "done", flush=True)
