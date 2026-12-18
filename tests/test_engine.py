"""Tests of the generic knowledge base, inference engine and plug-in discovery."""
import json, os, re
import pytest
from hdat import inference, ciphers as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB = inference.load_kb()


def _cert(cid):
    return next(c for c in KB["certificates"] if c["id"] == cid)


def test_rules_name_no_scheme():
    text = open(inference.KB_PATH).read()
    assert not re.search(r"\bS\d{1,2}\b", text), "rules must not refer to individual schemes"


def test_conditions_are_whitelisted():
    with pytest.raises(ValueError):
        inference._compile("__import__('os')")
    with pytest.raises(ValueError):
        inference._compile("open('x')")


def test_missing_fact_gives_insufficient_evidence():
    st, pid, text, used, trace = inference.evaluate(KB, _cert("LC"), {})
    assert st == "Insufficient evidence" and "missing" in text and used == {}


def test_lc_uses_size_mean_rule():
    tau = KB["thresholds"]["T_tau_npcr"]["value"]
    assert inference.evaluate(KB, _cert("LC"), {"lc_min_size_mean": tau, "lc_sizes": "64-1024", "beta": 0.0})[0] == "Verified"
    assert inference.evaluate(KB, _cert("LC"), {"lc_min_size_mean": tau - 1e-6, "lc_sizes": "64-1024", "beta": 0.0})[0] == "Contradicted"


def test_reference_calibration_uses_knowledge_base():
    src = open(os.path.join(ROOT, "experiments", "reference_calibration.py")).read()
    assert "inference.evaluate" in src and "lc_min_size_mean" in src


def test_constraint_state_bound_never_verified_conditionally():
    rec = inference.infer({"X": {}}, kb=KB)
    assert len(rec) == len(KB["certificates"]) and all(r["status"] == "Insufficient evidence" for r in rec)


def test_plugins_are_discovered_without_code_change():
    plug = C.load_plugins(os.path.join(ROOT, "plugins"))
    assert {"S15", "S16"} <= set(plug)
    assert not ({"S15", "S16"} & set(C.SCHEMES))


def test_archived_certificates_follow_engine():
    cert = json.load(open(os.path.join(ROOT, "results", "certificates.json")))
    assert len(cert) == 126 and all(r["premise"] is None or r["premise"].split(".")[0] == r["certificate"] for r in cert)
