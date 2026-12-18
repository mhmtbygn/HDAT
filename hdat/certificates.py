"""Mathematical audit certificates: thin wrapper around the generic inference engine.

issue(root) extracts the facts of every scheme found in the stored evidence (hdat/evidence.py) and runs
the knowledge base (hdat/kb/rules.json) through the engine (hdat/inference.py). No status is set by hand
and no rule refers to a scheme identifier. Certificates are screening outcomes, not certifications.
"""
import json, os
import pandas as pd
from hdat import evidence, inference

KB = inference.load_kb()
CERTS = [(c["id"], c["name"], c["question"]) for c in KB["certificates"]]
STATUSES = tuple(KB["statuses"])


def issue(root, schemes=None):
    F, P = evidence.collect(root)
    if schemes is not None:
        F = {s: F[s] for s in schemes if s in F}
    return inference.infer(F, P, KB)


def write(root, schemes=None, name="certificates.json", matrix="T_certificate_matrix.csv"):
    certs = issue(root, schemes)
    json.dump(certs, open(os.path.join(root, "results", name), "w"), indent=1, default=float)
    mat = pd.DataFrame([{"scheme": c["scheme"], "certificate": c["certificate"], "status": c["status"]} for c in certs]).pivot(
        index="certificate", columns="scheme", values="status").loc[[c[0] for c in CERTS]]
    mat.to_csv(os.path.join(root, "tables", matrix))
    return certs, mat
