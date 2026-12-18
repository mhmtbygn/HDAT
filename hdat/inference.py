"""Generic inference engine of HDAT (Algorithm 1).

The engine knows nothing about individual schemes. It reads the knowledge base (hdat/kb/rules.json),
evaluates the premises of every certificate in order on the facts of one scheme and returns the status
of the first premise that holds, with the premise identifier, the explanation and the facts it used.
A premise whose required facts are missing stops the evaluation with Insufficient evidence.
"""
import ast, json, os, re, string

KB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kb", "rules.json")
_ALLOWED = (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.USub, ast.Compare, ast.Lt, ast.LtE, ast.Gt, ast.GtE,
            ast.Eq, ast.NotEq, ast.In, ast.NotIn, ast.Name, ast.Load, ast.Constant, ast.Call, ast.Tuple, ast.BinOp, ast.Mult, ast.Add, ast.Sub, ast.Div)


def load_kb(path=KB_PATH):
    kb = json.load(open(path))
    for c in kb["certificates"]:
        for p in c["premises"]:
            p["_code"] = _compile(p["if"])
    for g in kb.get("constraints", []):
        g["_code"] = _compile(g["if"])
    return kb


def _compile(expr):
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError("disallowed syntax in rule condition: %r" % expr)
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Name) and node.func.id in ("has", "get")):
            raise ValueError("only has() and get() may be called in a rule condition: %r" % expr)
    return compile(tree, "<rule>", "eval")


class _Missing(Exception):
    pass


class _Facts(dict):
    def __missing__(self, k):
        raise _Missing(k)


def _names(expr):
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", expr))


class _Fmt(string.Formatter):
    def get_value(self, key, args, kw):
        v = kw.get(key)
        return "n/a" if v is None else v
    def format_field(self, value, spec):
        try:
            return super().format_field(value, spec)
        except (ValueError, TypeError):
            return str(value)


def evaluate(kb, cert, facts, roles=("applicability", "decision")):
    """Return (status, premise, explanation, used facts, trace) for one certificate and one fact set."""
    th = {k: v["value"] for k, v in kb["thresholds"].items()}
    env = _Facts(th); env.update({k: v for k, v in facts.items() if v is not None})
    env["has"] = lambda k: facts.get(k) is not None
    env["get"] = lambda k, d=None: facts.get(k) if facts.get(k) is not None else d
    trace = []
    for p in cert["premises"]:
        if p["role"] not in roles:
            continue
        miss = [r for r in p["requires"] if facts.get(r) is None]
        if miss:
            trace.append((p["id"], "missing: " + ", ".join(miss)))
            return "Insufficient evidence", p["id"], "required evidence missing (%s); no default verdict is issued" % ", ".join(miss), {}, trace
        try:
            ok = bool(eval(p["_code"], {"__builtins__": {}}, env))
        except _Missing as e:
            trace.append((p["id"], "missing: %s" % e.args[0]))
            return "Insufficient evidence", p["id"], "required evidence missing (%s); no default verdict is issued" % e.args[0], {}, trace
        trace.append((p["id"], ok))
        if ok:
            used = {k: facts[k] for k in _names(p["if"] + " " + p["explain"]) if k in facts}
            used.update({k: th[k] for k in _names(p["if"]) if k in th})
            return p["status"], p["id"], _Fmt().format(p["explain"], **{**th, **facts}), used, trace
    return "Insufficient evidence", None, "no premise applied", {}, trace


def infer(facts_by_scheme, provenance=None, kb=None):
    kb = kb or load_kb(); out = []
    for sc in sorted(facts_by_scheme, key=lambda s: (re.sub(r"\d+", "", s), int(re.sub(r"\D", "", s) or 0))):
        F = facts_by_scheme[sc]
        for c in kb["certificates"]:
            st, pid, text, used, trace = evaluate(kb, c, F)
            rec = {"certificate": c["id"], "name": c["name"], "scheme": sc, "question": c["question"], "status": st, "premise": pid,
                   "explanation": text, "evidence": used, "trace": [[a, b] for a, b in trace],
                   "provenance": {k: (provenance or {}).get(sc, {}).get(k) for k in used if (provenance or {}).get(sc, {}).get(k)},
                   "reconstruction_level": F.get("reconstruction_level")}
            for g in kb.get("constraints", []):
                if eval(g["_code"], {"__builtins__": {}}, {"certificate": c["id"], "status": rec["status"]}):
                    rec["status"] = g["then"]; rec["explanation"] += " [constraint %s: %s]" % (g["id"], g["explain"])
            out.append(rec)
    return out
