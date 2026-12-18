"""Held-out generalisation check: audit the plug-in schemes (plugins/*.py) with the unchanged code.

Steps: (1) check that the audit code and knowledge base match heldout/code_freeze.json; (2) run E1, E4, E5 and
E10 for every plug-in into the separate output root heldout/; (3) aggregate (analyse.py, revision_analysis.py);
(4) issue the certificates with the same engine and knowledge base; (5) compare HDC, LC and GDC with the
verdicts fixed in plugins/EXPECTED.json before any experiment was run. The 14 audited schemes are not touched.
Usage: python experiments/heldout_audit.py [--skip-experiments]
"""
import os, sys, json, glob, hashlib, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "heldout")


def code_hashes():
    fs = sorted(glob.glob(os.path.join(ROOT, "hdat", "**", "*.py"), recursive=True) + glob.glob(os.path.join(ROOT, "hdat", "kb", "*.json"))
                + [os.path.join(ROOT, "experiments", n + ".py") for n in ("run_experiments", "analyse", "revision_analysis")])
    return {os.path.relpath(f, ROOT): hashlib.sha256(open(f, "rb").read()).hexdigest() for f in fs}


def main():
    freeze = json.load(open(os.path.join(OUT, "code_freeze.json")))["files"]; now = code_hashes()
    changed = sorted(f for f in set(freeze) | set(now) if freeze.get(f) != now.get(f))
    env = dict(os.environ, HDAT_WORKDIR=OUT)
    from hdat import ciphers as C
    plug = sorted(C.PLUGINS, key=lambda s: int(s[1:]))
    if "--skip-experiments" not in sys.argv:
        for d in ("results", "tables"): os.makedirs(os.path.join(OUT, d), exist_ok=True)
        for s in plug:
            subprocess.run([sys.executable, "experiments/run_experiments.py", "E1", "E4", "E5", "--schemes", s], cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, "experiments/run_experiments.py", "E10", "--schemes", ",".join(plug)], cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, "experiments/analyse.py"], cwd=ROOT, env=env, check=True)
        subprocess.run([sys.executable, "experiments/revision_analysis.py"], cwd=ROOT, env=env, check=True)
    from hdat import certificates as CE
    certs, mat = CE.write(OUT)
    exp = json.load(open(os.path.join(ROOT, "plugins", "EXPECTED.json")))
    cmp = [dict(scheme=c["scheme"], certificate=c["certificate"], issued=c["status"], expected=exp[c["scheme"]][c["certificate"]], match=c["status"] == exp[c["scheme"]][c["certificate"]])
           for c in certs if c["scheme"] in exp and c["certificate"] in exp[c["scheme"]]]
    rep = {"plugins": plug, "code_changed_since_freeze": changed, "comparisons": cmp, "matched": sum(r["match"] for r in cmp), "n": len(cmp)}
    json.dump(rep, open(os.path.join(OUT, "heldout_report.json"), "w"), indent=1)
    print(mat.to_string()); print(json.dumps({k: v for k, v in rep.items() if k != "comparisons"}, indent=1))
    return rep


if __name__ == "__main__":
    main()
