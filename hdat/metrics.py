"""Differential and statistical metrics, with explicit units (bit, byte, pixel).

Conventions
-----------
* byte level : one 8-bit channel value. NPCR_byte = fraction of changed channel values
  (equal to the per-channel NPCR averaged over channels, the usual convention in the literature).
* pixel level: one spatial position (all channels). NPCR_pixel = fraction of positions with any changed channel.
* bit level  : BHD = fraction of differing ciphertext bits (bitwise Hamming distance).
"""
import numpy as np

N_LEVELS = 256
NPCR_STAR = 1.0 - 1.0 / N_LEVELS                  # Lemma 1
UACI_STAR = (N_LEVELS + 1) / (3.0 * N_LEVELS)    # Lemma 1
UACI_MAX = N_LEVELS / (2.0 * (N_LEVELS - 1))      # Lemma 2


def _as3(x):
    x = np.asarray(x)
    return x[..., None] if x.ndim == 2 else x


def changed_mask(c1, c2, tol=1e-9):
    c1, c2 = np.asarray(c1), np.asarray(c2)
    if np.issubdtype(c1.dtype, np.floating) or np.issubdtype(c2.dtype, np.floating):
        return np.abs(c1.astype(float) - c2.astype(float)) > tol
    return c1 != c2


def npcr_byte(c1, c2):
    return float(np.mean(changed_mask(c1, c2)))


def npcr_pixel(c1, c2):
    m = _as3(changed_mask(c1, c2))
    return float(np.mean(m.any(axis=-1)))


def uaci(c1, c2):
    return float(np.mean(np.abs(np.asarray(c1, float) - np.asarray(c2, float))) / 255.0)


def bhd(c1, c2):
    a = np.clip(np.round(np.asarray(c1, float)), 0, 255).astype(np.uint8)
    b = np.clip(np.round(np.asarray(c2, float)), 0, 255).astype(np.uint8)
    return float(np.unpackbits(a ^ b).mean())


def msb_disagreement(c1, c2):
    a = np.clip(np.round(np.asarray(c1, float)), 0, 255).astype(np.uint8)
    b = np.clip(np.round(np.asarray(c2, float)), 0, 255).astype(np.uint8)
    return float(np.mean((a >> 7) != (b >> 7)))


def shannon_entropy(c):
    a = np.clip(np.round(np.asarray(c, float)), 0, 255).astype(np.uint8).ravel()
    p = np.bincount(a, minlength=256) / a.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def adjacent_correlation(c):
    a = _as3(np.asarray(c, float))
    out = {}
    for nm, (s1, s2) in {"h": ((slice(None), slice(None, -1)), (slice(None), slice(1, None))),
                         "v": ((slice(None, -1), slice(None)), (slice(1, None), slice(None))),
                         "d": ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(1, None)))}.items():
        vals = []
        for k in range(a.shape[2]):
            x, y = a[s1 + (k,)].ravel(), a[s2 + (k,)].ravel()
            vals.append(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else np.nan)
        out[nm] = float(np.nanmean(vals))
    return out


def pair_metrics(c1, c2):
    return {"npcr_byte": npcr_byte(c1, c2), "npcr_pixel": npcr_pixel(c1, c2), "uaci": uaci(c1, c2),
            "bhd": bhd(c1, c2), "msb_dis": msb_disagreement(c1, c2)}


# ---------------------------------------------------------------- HDAT indices
def hdi(npcr_full, npcr_frozen, uaci_full, uaci_frozen):
    """Hash Dependency Index (Definition 6). Paired quantities obtained under identical conditions.

    HDI_N = (N_full - N_frozen) / N*            in [-1/N*, 1/N*], no division by a measured value
    HDI_U = (d_frozen - d_full) / D_max,  d = |U - U*|, D_max = max(U*, U_max - U*) = U*
    HDI   = (HDI_N + HDI_U) / 2
    """
    hn = (np.asarray(npcr_full) - np.asarray(npcr_frozen)) / NPCR_STAR
    dmax = max(UACI_STAR, UACI_MAX - UACI_STAR)
    hu = (np.abs(np.asarray(uaci_frozen) - UACI_STAR) - np.abs(np.asarray(uaci_full) - UACI_STAR)) / dmax
    return hn, hu, (hn + hu) / 2.0


def idi(influence_sizes, n_units):
    """Intrinsic Diffusion Index (Definition 7): best, worst and mean normalised influence."""
    s = np.asarray(influence_sizes, float) / n_units
    return {"idi_max": float(s.max()), "idi_min": float(s.min()), "idi_mean": float(s.mean())}


def diffusion_exponent(sizes_n, influence_counts):
    """Size-independent diffusion exponent beta: |I| ~ n^beta (least squares on log-log)."""
    x = np.log(np.asarray(sizes_n, float)); y = np.log(np.maximum(np.asarray(influence_counts, float), 1e-12))
    A = np.vstack([x, np.ones_like(x)]).T
    beta, c = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(beta), float(c)
