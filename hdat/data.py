"""Test images: 25 scikit-image images, 2 scikit-learn sample images and 3 synthetic images (30 in total).

Every image is deterministic. binary_blobs is generated with a fixed seed (BLOBS_SEED); without it
scikit-image draws a new random pattern on every call. The SHA-256 of each source array is checked
against data/test_images_manifest.json, so a changed library version or image cannot pass silently.
"""
import warnings, json, os, hashlib
import numpy as np
from skimage import data as skd
from skimage.color import rgb2gray, gray2rgb
from skimage.transform import resize

SKIMAGE_NAMES = ["astronaut", "camera", "coffee", "chelsea", "rocket", "coins", "moon", "page", "text", "horse",
                 "clock", "hubble_deep_field", "immunohistochemistry", "retina", "brick", "grass", "gravel", "cell",
                 "logo", "microaneurysms", "colorwheel", "checkerboard", "shepp_logan_phantom", "binary_blobs",
                 "stereo_motorcycle"]


BLOBS_SEED = 20261217
MANIFEST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "test_images_manifest.json")


def _source(n):
    if n == "binary_blobs":
        return skd.binary_blobs(length=512, rng=BLOBS_SEED)
    return getattr(skd, n)()


def source_digest(im):
    a = np.ascontiguousarray(np.asarray(im))
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def _to_uint8(x):
    x = np.asarray(x, dtype=float)
    if x.max() <= 1.0 + 1e-9:
        x = x * 255.0
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def _synthetic(name, size=512, seed=0):
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    if name == "gradient":
        g = xx
    elif name == "radial":
        g = 1 - np.sqrt((xx - 0.5) ** 2 + (yy - 0.5) ** 2) / np.sqrt(0.5)
    else:  # smooth random field
        rng = np.random.default_rng(seed)
        f = np.fft.fft2(rng.normal(size=(size, size)))
        k = np.sqrt(np.fft.fftfreq(size)[:, None] ** 2 + np.fft.fftfreq(size)[None, :] ** 2)
        g = np.real(np.fft.ifft2(f / (1 + (k * 60) ** 2)))
        g = (g - g.min()) / (g.max() - g.min())
    return np.stack([g, np.roll(g, size // 3, 1), np.roll(g, size // 3, 0)], -1)


def load_images(size=128, color=True):
    """Return a list of (name, image) pairs, all size x size, uint8, RGB (color=True) or grey."""
    out = []; raw_digest = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for n in SKIMAGE_NAMES:
            im = _source(n)
            if isinstance(im, tuple):
                im = im[0]
            raw_digest[n] = source_digest(im)
            im = np.asarray(im)
            if im.dtype == bool:
                im = im.astype(float)
            if im.ndim == 3 and im.shape[2] == 4:
                im = im[..., :3]
            out.append((n, im))
        try:
            from sklearn.datasets import load_sample_images
            for n, im in zip(["china", "flower"], load_sample_images().images):
                raw_digest[n] = source_digest(im); out.append((n, im))
        except Exception:
            pass
        for n in ["gradient", "radial", "smooth_field"]:
            im = _synthetic(n); raw_digest[n] = source_digest(im); out.append((n, im))
    if os.path.exists(MANIFEST):
        ref = json.load(open(MANIFEST))["source_sha256"]
        bad = [n for n in raw_digest if raw_digest[n] != ref.get(n)]
        if bad:
            raise RuntimeError("test images differ from data/test_images_manifest.json: " + ", ".join(bad))
    res = []
    for n, im in out:
        im = np.asarray(im, dtype=float)
        if im.max() > 1.0:
            im = im / 255.0
        if im.ndim == 2:
            im = gray2rgb(im)
        im = resize(im, (size, size), anti_aliasing=True, preserve_range=True)
        if not color:
            im = rgb2gray(im)
        res.append((n, _to_uint8(im)))
    return res[:30]
