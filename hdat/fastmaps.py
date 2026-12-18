"""Fast iterated maps for S7-S10. The C file _fastmaps.c is compiled once (gcc, -ffp-contract=off so that the
results equal the pure-Python twins bit for bit); without a compiler the Python twins are used."""
import ctypes, math, os, subprocess, tempfile
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "_fastmaps.c")
_LIB = None


def _load():
    global _LIB
    if _LIB is not None:
        return _LIB or None
    so = os.path.join(_HERE, "_fastmaps.so")
    try:
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(_SRC):
            fd, tmp = tempfile.mkstemp(suffix=".so", dir=_HERE)
            os.close(fd)
            try:
                subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-fPIC", "-shared", _SRC, "-o", tmp, "-lm"], check=True, capture_output=True)
                os.replace(tmp, so)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
        _LIB = ctypes.CDLL(so)
    except Exception:
        _LIB = False
        return None
    return _LIB


_D = ctypes.c_double; _I = ctypes.c_int; _P = ctypes.POINTER(ctypes.c_double)


def _ptr(a):
    return a.ctypes.data_as(_P)


# ------------------------------------------------------------------ Lorenz (S7)
def lorenz(x, y, z, n, a=10.0, b=8.0 / 3.0, c=28.0, h=0.01, transient=1000, force_python=False):
    out = np.empty((n, 3))
    lib = None if force_python else _load()
    if lib:
        lib.lorenz_rk4(_D(x), _D(y), _D(z), _D(a), _D(b), _D(c), _D(h), _I(transient), _I(n), _ptr(out)); return out
    f = lambda x, y, z: (a * (y - x), c * x - y - x * z, x * y - b * z)
    for t in range(transient + n):
        k1 = f(x, y, z); k2 = f(x + h / 2 * k1[0], y + h / 2 * k1[1], z + h / 2 * k1[2])
        k3 = f(x + h / 2 * k2[0], y + h / 2 * k2[1], z + h / 2 * k2[2]); k4 = f(x + h * k3[0], y + h * k3[1], z + h * k3[2])
        x += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); y += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        z += h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        if t >= transient: out[t - transient] = (x, y, z)
    return out


# ------------------------------------------------------------------ coupled sine-logistic map (S8)
def alfarajat(x, y, th, n0, n, force_python=False):
    out = np.empty(n)
    lib = None if force_python else _load()
    if lib:
        lib.alfarajat_map(_D(x), _D(y), _D(th), _I(n0), _I(n), _ptr(out)); return out
    for t in range(n0 + n):
        x, y = (math.sin(math.pi * (4 * th * x * (1 - x) + (1 - th) * math.sin(math.pi * y))),
                math.sin(math.pi * (4 * th * y * (1 - y) + (1 - th) * math.sin(math.pi * x))))
        if t >= n0: out[t - n0] = (x + y) / 2
    return out


# ------------------------------------------------------------------ 2D map as printed (S9)
def taqi(x, y, n, r1=0.98, r2=0.66, s1=0.18, s2=0.15, force_python=False):
    out = np.empty((n, 2))
    lib = None if force_python else _load()
    if lib:
        lib.taqi_map(_D(x), _D(y), _D(r1), _D(r2), _D(s1), _D(s2), _I(n), _ptr(out)); return out
    for t in range(n):
        x, y = r1 * x * (1 - x) + s1 * y * y, r2 * y * (1 - y) + s2 * x * x + x * y
        out[t] = (x, y)
    return out


# ------------------------------------------------------------------ six-dimensional system (S10)
SUN_DELTA = (10.0, 76.0, 3.0, 0.2, 0.1)


def sun6d(s0, n, h=0.01, transient=600, delta=SUN_DELTA, force_python=False):
    out = np.empty((n, 6)); s0 = np.array(s0, float); d = np.array(delta, float)
    lib = None if force_python else _load()
    if lib:
        lib.sun6d_rk4(_ptr(s0), _ptr(d), _D(h), _I(transient), _I(n), _ptr(out)); return out
    def f(s):
        return [d[0] * (s[1] - s[0]) + s[3], d[1] * s[0] - s[0] * s[2] + s[3], s[0] * s[1] - s[2] - s[3],
                -d[2] * (s[0] + s[1]) + s[4], -s[1] - d[3] * s[4] + s[5], -d[4] * (s[0] + s[4])]
    s = list(s0)
    for t in range(transient + n):
        k1 = f(s); k2 = f([s[i] + h / 2 * k1[i] for i in range(6)]); k3 = f([s[i] + h / 2 * k2[i] for i in range(6)])
        k4 = f([s[i] + h * k3[i] for i in range(6)])
        s = [s[i] + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(6)]
        if t >= transient: out[t - transient] = s
    return out


# ------------------------------------------------------------------ swap-based permutations (S8, S10)
_L = ctypes.POINTER(ctypes.c_long)


def fy_perm(a, force_python=False):
    """Index array p such that X[p] equals X after the Fisher-Yates swaps driven by a (S8)."""
    a = np.ascontiguousarray(a, float); n = a.size; p = np.empty(n, np.int64)
    lib = None if force_python else _load()
    if lib and ctypes.sizeof(ctypes.c_long) == 8:
        lib.fy_perm(_ptr(a), ctypes.c_long(n), p.ctypes.data_as(_L)); return p
    q = list(range(n)); al = a.tolist()
    for i in range(n - 1, 0, -1):
        j = min(i, max(0, int(math.floor(al[i] * (i + 1))))); q[i], q[j] = q[j], q[i]
    return np.array(q, np.int64)


def swap_perm(z, force_python=False):
    """Index array p such that X[p] equals X after swapping X[l] with X[z[l]] for l = 0, 1, ... (S10)."""
    z = np.ascontiguousarray(z, np.int64); n = z.size; p = np.empty(n, np.int64)
    lib = None if force_python else _load()
    if lib and ctypes.sizeof(ctypes.c_long) == 8:
        lib.swap_perm(z.ctypes.data_as(_L), ctypes.c_long(n), p.ctypes.data_as(_L)); return p
    q = list(range(n)); zl = z.tolist()
    for l in range(n):
        j = zl[l]; q[l], q[j] = q[j], q[l]
    return np.array(q, np.int64)


# ------------------------------------------------------------------ five-dimensional system (S12)
ARIOUA_P = (10.0, 8.0 / 3.0, 28.0, 1.0, 5.0)        # a, b, c, d, e


def arioua5d(s0, n, h=0.01, transient=1000, p=ARIOUA_P, force_python=False):
    out = np.empty((n, 5)); s0 = np.array(s0, float); pp = np.array(p, float)
    lib = None if force_python else _load()
    if lib:
        lib.arioua5d_rk4(_ptr(s0), _ptr(pp), _D(h), _I(transient), _I(n), _ptr(out)); return out
    a, b, c, d, e = p
    f = lambda s: [a * (s[1] - s[0]) + s[1] * s[2], c * s[0] - s[0] * s[2] + s[1], s[0] * s[1] - b * s[2], -s[1] * s[2] + d * s[3], s[0] * s[2] - e * s[4]]
    s = list(s0)
    for t in range(transient + n):
        k1 = f(s); k2 = f([s[i] + h / 2 * k1[i] for i in range(5)]); k3 = f([s[i] + h / 2 * k2[i] for i in range(5)]); k4 = f([s[i] + h * k3[i] for i in range(5)])
        s = [s[i] + h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(5)]
        if t >= transient: out[t - transient] = s
    return out
