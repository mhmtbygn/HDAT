"""E20: image-cluster equivalence, non-inferiority, factorial contrasts and screening sensitivity on the E1 rows.

E1 uses matched perturbations (same image, key, row, column, channel and bit in every configuration);
entropy is analysed with NPCR and UACI; the entropy-attribution (EAC) evidence is a pair of one-sided tests per
metric (non-inferiority of the non-chaotic generator, superiority of the chaotic one and, descriptively,
superiority of the non-chaotic one), Holm-adjusted.
Margins are exploratory screening margins fixed before the run, not security thresholds.
"""
import os
from pathlib import Path
import numpy as np, pandas as pd, json
from scipy import stats
ROOT = Path(os.environ.get('HDAT_WORKDIR', Path(__file__).resolve().parents[1]))
MARGINS = {"npcr_byte": 0.2, "uaci": 0.5, "entropy": 0.01}          # pp, pp, bit
UNITS = {"npcr_byte": 100.0, "uaci": 100.0, "entropy": 1.0}
U_STAR = 100.0 * 257.0 / 768.0                                        # random-cipher UACI (%)


def holm(p):
    p = np.asarray(p, float); ix = np.argsort(p); q = np.empty(len(p))
    q[ix] = np.minimum(1, np.maximum.accumulate(p[ix] * (len(p) - np.arange(len(p))))); return q


def tost(d, margin):
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0: return float(abs(m) >= margin), m, m
    t = stats.t.ppf(.95, n - 1)
    return max(stats.t.sf((m + margin) / se, n - 1), stats.t.cdf((m - margin) / se, n - 1)), m - t * se, m + t * se


def one_sided(d, margin):
    """p for H0: mean(d) >= margin (non-inferiority of the alternative) and for H0: mean(d) <= margin (superiority of full)."""
    d = np.asarray(d, float); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return (0.0 if m < margin else 1.0), (0.0 if m > margin else 1.0), m, m
    t = (m - margin) / se; tq = stats.t.ppf(.95, n - 1)
    return float(stats.t.cdf(t, n - 1)), float(stats.t.sf(t, n - 1)), m - tq * se, m + tq * se


def main():
    x = pd.concat([pd.read_csv(f) for f in sorted((ROOT / 'results').glob('E1_ablation_*.csv'))], ignore_index=True)
    n_sc = x.scheme.nunique()
    assert x.groupby(['scheme', 'config']).size().eq(120).all()
    out = []; fx = []; sens = []; eac = []; rng = np.random.default_rng(20261217)
    for metric, margin in MARGINS.items():
        for sc, g in x.groupby('scheme'):
            a = g.groupby(['image', 'config'])[metric].mean().unstack() * UNITS[metric]
            assert len(a) == 30 and not a.isna().any().any()
            for b in ['chaosfree', 'hashonly']:
                d = (a.full - a[b]).to_numpy(); p, l, h = tost(d, margin); bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
                out.append(dict(scheme=sc, metric=metric, comparison='full-' + b, n_images=len(d), mean_diff=d.mean(), ci90_lo=l, ci90_hi=h,
                                bootstrap95_lo=np.quantile(bs, .025), bootstrap95_hi=np.quantile(bs, .975), margin=margin, p_tost=p,
                                p_half_margin=tost(d, margin / 2)[0], p_double_margin=tost(d, margin * 2)[0]))
            # EAC evidence: chaotic generator against the non-chaotic PCG64 generator
            if metric == 'uaci':
                d = (np.abs(a.chaosfree - U_STAR) - np.abs(a.full - U_STAR)).to_numpy()   # > 0: full closer to the random-cipher value
                label = 'uaci_deviation'
            else:
                d = (a.full - a.chaosfree).to_numpy(); label = metric
            p_ni, p_sup, lo, hi = one_sided(d, margin)
            p_rep = one_sided(d, -margin)[0]   # H0: mean(d) >= -margin; rejection: PCG64 better than the full scheme by more than the margin
            eac.append(dict(scheme=sc, metric=label, mean_advantage_full=d.mean(), ci90_lo=lo, ci90_hi=hi, margin=margin, p_noninferior=p_ni, p_superior=p_sup,
                            p_replacement_superior=p_rep))
            if metric in ('npcr_byte', 'uaci'):
                for label2, d2 in [('hash_main', ((a.full - a.frozen) + (a.chaosfree - a.frozen_chaosfree)) / 2), ('chaos_main', ((a.full - a.chaosfree) + (a.frozen - a.frozen_chaosfree)) / 2),
                                   ('interaction', (a.full - a.chaosfree) - (a.frozen - a.frozen_chaosfree))]:
                    d2 = d2.to_numpy(); bs = d2[rng.integers(0, len(d2), (10000, len(d2)))].mean(1)
                    fx.append(dict(scheme=sc, metric=metric, contrast=label2, mean_pp=d2.mean(), bootstrap95_lo=np.quantile(bs, .025), bootstrap95_hi=np.quantile(bs, .975)))
            if metric == 'npcr_byte':
                for cut in [95, 98, 99, 99.5, 99.5292, 99.6094]:
                    sens.append(dict(scheme=sc, threshold_percent=cut, mean_frozen_npcr_percent=a.frozen.mean(), passes_mean=bool(a.frozen.mean() >= cut)))
    df = pd.DataFrame(out)
    for p in ['p_tost', 'p_half_margin', 'p_double_margin']: df[p + '_holm'] = holm(df[p])
    df['equivalent_holm'] = df.p_tost_holm < .05
    E = pd.DataFrame(eac); E['p_noninferior_holm'] = holm(E.p_noninferior); E['p_superior_holm'] = holm(E.p_superior)
    E['noninferior'] = E.p_noninferior_holm < .05; E['superior'] = E.p_superior_holm < .05
    E['p_replacement_superior_holm'] = holm(E.p_replacement_superior); E['replacement_superior'] = E.p_replacement_superior_holm < .05
    df.to_csv(ROOT / 'tables/T_E20_equivalence.csv', index=False); pd.DataFrame(fx).to_csv(ROOT / 'tables/T_E20_factorial.csv', index=False)
    pd.DataFrame(sens).to_csv(ROOT / 'tables/T_E20_threshold_sensitivity.csv', index=False); E.to_csv(ROOT / 'tables/T_E20_eac.csv', index=False)
    # Pairing verification: every perturbation group must share one location and bit across the nine configurations
    keys = [c for c in ['row', 'col', 'bit', 'channel'] if c in x]
    z = x.groupby(['scheme', 'image', 'key', 'pert'])[keys].nunique()
    summary = {'rows': len(x), 'schemes': n_sc, 'images_per_scheme': 30, 'perturbation_label_groups': len(z),
               'groups_with_different_locations_or_bits': int((z > 1).any(axis=1).sum()),
               'primary_equivalence_count': int(df.equivalent_holm.sum()), 'tests': len(df),
               'half_margin_count': int((df.p_half_margin_holm < .05).sum()), 'double_margin_count': int((df.p_double_margin_holm < .05).sum()),
               'by_comparison': {str(k): int(v) for k, v in df.groupby(['metric', 'comparison']).equivalent_holm.sum().items()},
               'eac_tests': len(E), 'eac_noninferior': int(E.noninferior.sum()), 'eac_superior': int(E.superior.sum()),
               'eac_replacement_superior': int(E.replacement_superior.sum())}
    print(json.dumps(summary, indent=2)); (ROOT / 'results/E20_revision_summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
