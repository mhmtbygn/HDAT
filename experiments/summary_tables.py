"""Summary tables derived from the certificates and the evidence.

T_RSC_claims.csv          each key-space claim against the bound that the evidence provides, with the variable of each
T_certificates_subsets.csv status counts for all schemes, without S6, for reconstruction levels A and B, and for levels A and B
                           whose reproduced full-scheme NPCR agrees with the published value
results/subset_findings.json  the main HDC finding recomputed on the same subsets
"""
import os, sys, json
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import evidence

WORK = os.environ.get("HDAT_WORKDIR", ROOT); RES = os.path.join(WORK, "results"); TAB = os.path.join(WORK, "tables")
LOW_NPCR = 0.005          # "freezing removed near-global diffusion": mean frozen NPCR below 0.5 %


def main():
    F, _ = evidence.collect(WORK); certs = json.load(open(os.path.join(RES, "certificates.json")))
    st = {(c["scheme"], c["certificate"]): c["status"] for c in certs}
    rows = []
    for sc, f in F.items():
        rows.append(dict(scheme=sc, claim_state=f.get("key_space_claim_state"), claimed_bits=f.get("key_space_claim_bits"), claimed_variable=f.get("key_space_claim_variable"),
                         bound_kind=f.get("state_bound_kind"), bound_variable=f.get("state_bound_variable"), bound_bits=f.get("state_bound_bits"),
                         bound_covers_claim=f.get("state_bound_covers_claim"), RSC=st.get((sc, "RSC"))))
    key = lambda s: int(s[1:])
    pd.DataFrame(rows).sort_values("scheme", key=lambda c: c.map(key)).to_csv(os.path.join(TAB, "T_RSC_claims.csv"), index=False)
    subsets = {"all": list(F), "without_S6": [s for s in F if s != "S6"],
               "levels_A_B": [s for s in F if F[s].get("reconstruction_level") in ("A", "B")],
               "levels_A_B_numerical_agreement": [s for s in F if F[s].get("reconstruction_level") in ("A", "B") and F[s].get("numerical_agreement") == "agrees"]}
    cnt, find = [], {}
    for name, ss in subsets.items():
        c = pd.Series([st[(s, k)] for s in ss for k in {k for (_, k) in st}]).value_counts()
        cnt.append(dict(subset=name, n_schemes=len(ss), n_records=int(c.sum()), **c.to_dict()))
        app = [s for s in ss if F[s].get("has_plaintext_derivation")]
        low = [s for s in app if F[s].get("frozen_npcr_mean", 1) < LOW_NPCR]
        find[name] = dict(schemes=sorted(ss, key=key), with_plaintext_derivation=len(app), frozen_npcr_below_0_5_percent=len(low),
                          fraction=len(low) / len(app) if app else None, HDC_contradicted=sum(st[(s, "HDC")] == "Contradicted" for s in app),
                          retained=sorted(set(app) - set(low), key=key))
    pd.DataFrame(cnt).fillna(0).to_csv(os.path.join(TAB, "T_certificates_subsets.csv"), index=False)
    json.dump(find, open(os.path.join(RES, "subset_findings.json"), "w"), indent=1)
    print(pd.DataFrame(cnt).fillna(0).to_string()); print(json.dumps(find, indent=1)); print(pd.read_csv(os.path.join(TAB, "T_RSC_claims.csv")).to_string())


if __name__ == "__main__":
    main()
