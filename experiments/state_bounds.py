"""E9b: analytic upper bounds on reachable generator states (representable doubles). Writes results/E9b_state_bounds.json."""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from hdat import mathematical_audit as MA

if __name__ == "__main__":
    out = MA.state_upper_bounds()
    json.dump(out, open(os.path.join(ROOT, "results", "E9b_state_bounds.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
