"""Differential Dependency Graphs (DDG).

Nodes are ciphertext/plaintext units (bytes). Three graphs are distinguished:
  F(P)  functional DDG at plaintext P: u -> v if flipping a tested bit of input u changes output v;
  E_R   envelope DDG: union of F(P) over R random plaintexts;
  S     structural DDG: the dependency allowed by the composition of the layer templates (Theorem 3).
F(P) subset E_R subset S holds by construction; F and E are measured, S is bounded analytically.
"""
import numpy as np
import networkx as nx


def functional_ddg(encrypt, P, bits=(0, 7), units=None):
    """Boolean matrix A[u, v]: output byte v changes when bit b of input byte u is flipped (any tested b)."""
    flat = P.reshape(-1); n = flat.size; C0 = np.asarray(encrypt(P), float).reshape(-1)
    A = np.zeros((n, C0.size), bool)
    for u in (range(n) if units is None else units):
        for b in bits:
            Q = flat.copy(); Q[u] ^= np.uint8(1 << b)
            A[u] |= np.abs(np.asarray(encrypt(Q.reshape(P.shape)), float).reshape(-1) - C0) > 1e-9
    return A


def closure_depth(A, max_iter=64):
    """Iterate the dependency relation (as if the cipher were applied repeatedly) until reachability stops growing.
    Returns (depth, final reachability density). depth = number of compositions needed to reach the fixed point."""
    R = A.copy(); Ai = A.astype(np.int32)
    for k in range(1, max_iter + 1):
        Rn = R | ((R.astype(np.int32) @ Ai) > 0)
        if Rn.sum() == R.sum():
            return k, float(R.mean())
        R = Rn
    return max_iter, float(R.mean())


def shortest_path_matrix(A, max_k=256):
    """All-pairs shortest path lengths by Boolean matrix powers (unreachable pairs get a large value)."""
    n = A.shape[0]; D = np.full((n, n), 10 ** 6, np.int64); np.fill_diagonal(D, 0)
    R = A.copy(); Ai = A.astype(np.int32); k = 1
    while k <= max_k:
        new = R & (D > k)
        if not new.any():
            break
        D[new] = k; R = (R.astype(np.int32) @ Ai) > 0; k += 1
    return D


def graph_metrics(A):
    n = A.shape[0]; out_deg = A.sum(1); in_deg = A.sum(0)
    G = nx.from_numpy_array(A.astype(np.int8), create_using=nx.DiGraph)
    G.remove_edges_from(nx.selfloop_edges(G))
    sccs = list(nx.strongly_connected_components(G)); big = sorted(max(sccs, key=len))
    D = shortest_path_matrix(A)
    if len(big) > 1:
        sub = D[np.ix_(big, big)]; off = ~np.eye(len(big), dtype=bool)
        diam = int(sub[off].max()); aspl = float(sub[off].mean())
    else:
        diam, aspl = 0, 0.0
    p = out_deg / out_deg.sum() if out_deg.sum() > 0 else np.ones(n) / n; p = p[p > 0]
    ev = np.abs(np.linalg.eigvals(A.astype(float))).max() if n <= 1024 else float("nan")
    depth, reach = closure_depth(A)
    return {"nodes": int(n), "edges": int(A.sum()), "density": float(A.mean()),
            "out_degree_mean": float(out_deg.mean()), "out_degree_max": int(out_deg.max()), "out_degree_min": int(out_deg.min()),
            "in_degree_mean": float(in_deg.mean()), "in_degree_max": int(in_deg.max()),
            "weak_components": nx.number_weakly_connected_components(G), "strong_components": len(sccs),
            "largest_scc": len(big), "diameter_largest_scc": diam, "avg_shortest_path_largest_scc": aspl,
            "spectral_radius_over_n": float(ev / n), "outdegree_entropy_bits": float(-(p * np.log2(p)).sum()),
            "closure_depth": depth, "closure_density": reach}


def layered_hash_graph(n_plain, hash_active=True):
    """Multi-layer DDG with hash, state, keystream and ciphertext nodes; used to show the effect of freezing the hash.
    Returns the composite plaintext-to-ciphertext Boolean matrix for a diffusion layer that is the identity."""
    D = np.eye(n_plain, dtype=bool)                      # diffusion with no spreading (worst case)
    if not hash_active:
        return D
    P2H = np.ones((n_plain, 1), bool); H2K = np.ones((1, 1), bool); K2C = np.ones((1, n_plain), bool)
    via_hash = ((P2H.astype(int) @ H2K.astype(int) @ K2C.astype(int)) > 0)
    return D | via_hash
