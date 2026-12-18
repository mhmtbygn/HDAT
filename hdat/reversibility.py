"""Reversibility certificates: exhaustive injectivity checks of elementary operations and system-level tests."""
import numpy as np


def _injective_binary(op, domain_a, domain_b):
    """For every fixed b, is a -> op(a, b) injective on domain_a? Returns the list of b for which it is not."""
    bad = []
    for b in domain_b:
        outs = [op(a, b) for a in domain_a]
        if len(set(outs)) < len(outs):
            bad.append(b)
    return bad


def operation_catalogue():
    Z256 = range(256); Z4 = range(4); B = range(2)
    cat = {
        "XOR (bytes)": _injective_binary(lambda a, b: a ^ b, Z256, Z256),
        "XNOR (bits)": _injective_binary(lambda a, b: 1 - (a ^ b), B, B),
        "Addition mod 256": _injective_binary(lambda a, b: (a + b) % 256, Z256, Z256),
        "DNA addition (Z4)": _injective_binary(lambda a, b: (a + b) % 4, Z4, Z4),
        "DNA subtraction (Z4)": _injective_binary(lambda a, b: (a - b) % 4, Z4, Z4),
        "DNA XOR": _injective_binary(lambda a, b: a ^ b, Z4, Z4),
        "AND": _injective_binary(lambda a, b: a & b, B, B),
        "OR": _injective_binary(lambda a, b: a | b, B, B),
        "NAND": _injective_binary(lambda a, b: 1 - (a & b), B, B),
        "NOR": _injective_binary(lambda a, b: 1 - (a | b), B, B),
        "Byte quantisation floor(256u)": None, "Rounding of real values": None,
    }
    out = {}
    for k, v in cat.items():
        if v is None:
            out[k] = {"bijective": False, "witness": "many-to-one by construction"}
        else:
            out[k] = {"bijective": len(v) == 0, "non_injective_for_fixed_second_input": v}
    # S1 cross-channel mixing, exhaustive over all 2^24 triples
    r, g, b = np.meshgrid(np.arange(256), np.arange(256), np.arange(256), indexing="ij")
    r1 = (r + g) % 256; g1 = (g + b) % 256; b1 = (b + r1) % 256
    code = (r1.astype(np.int64) << 16) | (g1.astype(np.int64) << 8) | b1
    out["S1 cross-channel mixing (all 2^24 triples)"] = {"bijective": bool(np.unique(code).size == 2 ** 24)}
    # Table 1 of S6: the 'modified' gates equal the plain gates
    mod_and = {(1, 1): 1, (1, 0): 0, (0, 1): 0, (0, 0): 0 & 1}; mod_or = {(1, 1): 1 | 0, (1, 0): 1, (0, 1): 1, (0, 0): 0}
    out["S6 modified AND equals AND"] = {"equal": all(mod_and[(a, c)] == (a & c) for a in B for c in B)}
    out["S6 modified OR equals OR"] = {"equal": all(mod_or[(a, c)] == (a | c) for a in B for c in B)}
    return out


def rounding_counterexample():
    """Two distinct real ciphertexts that round to the same 8-bit value, and an out-of-range value that clips."""
    return {"values": [100.25, 99.875], "rounded": [int(np.round(100.25)), int(np.round(99.875))],
            "collide_after_rounding": bool(np.round(100.25) == np.round(99.875)),
            "clip(-12.5) == clip(-3.0) == 0": bool(np.clip(-12.5, 0, 255) == np.clip(-3.0, 0, 255) == 0)}
