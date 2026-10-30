"""Issue #54: A4 Context Agent + Level 2 reporting.

Context tests use a small hand-built prior (the agent's math, not the
fitted table); the fitted configs/context_prior.json is exercised by the
default-constructor test when present."""

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dermaguard.agents.context import ContextAgent

PRIOR = {
    "marginal": 0.20,
    "alpha": 20.0,
    "cells": {"3|back": {"n": 100, "high_risk": 40, "score": 0.3667}},
    "by_band": {"3": {"n": 500, "high_risk": 150, "score": 0.2885},
                "0": {"n": 500, "high_risk": 25, "score": 0.0692}},
    "by_site": {"back": {"n": 300, "high_risk": 90, "score": 0.2824}},
    "cutoffs": {"p50": 0.12, "p85": 0.35},
}


def agent():
    return ContextAgent(prior=PRIOR)


def test_all_fields_present():
    r = agent().assess("I1", {"age": 72, "sex": "male", "localization": "back"})
    assert r.missing_fields == []
    assert r.age == 72 and r.sex == "male" and r.localization == "back"
    assert r.risk_score == 0.3667  # the (band 3, back) cell
    assert r.risk_indicator == "HIGH"  # >= p85 cutoff 0.35
    assert any("40%" in e and "20%" in e for e in r.evidence), r.evidence
    r.validate()


def test_each_field_missing():
    a = agent()
    r = a.assess("I2", {"age": "unknown", "sex": "female", "localization": "back"})
    assert r.missing_fields == ["age"] and r.age is None
    assert r.risk_score == 0.2824  # site-only fallback
    r = a.assess("I3", {"age": 25, "sex": "", "localization": "scalp"})
    assert r.missing_fields == ["sex"] and r.sex is None
    assert r.risk_score == 0.0692  # band-only fallback (band 0)
    r = a.assess("I4", {"age": 72, "sex": "male", "localization": None})
    assert r.missing_fields == ["localization"]
    assert r.risk_score == 0.2885  # band-only fallback (band 3)
    r = a.assess("I5", {"age": float("nan"), "sex": "female", "localization": "back"})
    assert r.missing_fields == ["age"]  # NaN counts as missing, never imputed


def test_all_missing_is_unknown():
    r = agent().assess("I6", {"age": None, "sex": "unknown", "localization": ""})
    assert r.risk_indicator == "UNKNOWN" and r.risk_score is None
    assert r.missing_fields == ["age", "sex", "localization"]
    r = agent().assess("I7", None)
    assert r.risk_indicator == "UNKNOWN"


def test_default_prior_loads_and_pipeline_wires_in():
    if not (ROOT / "configs/context_prior.json").exists():
        print("  (skipped: configs/context_prior.json not fitted yet)")
        return
    r = ContextAgent().assess("I8", {"age": 72, "sex": "male", "localization": "back"})
    assert r.risk_indicator in ("LOW", "ELEVATED", "HIGH") and r.risk_score is not None
    from dermaguard.pipeline import _optional_agent
    assert isinstance(_optional_agent("context", "ContextAgent"), ContextAgent)


def _load17():
    spec = importlib.util.spec_from_file_location("report17", ROOT / "scripts/17_report_level2.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_level2_report_math():
    mod = _load17()
    def rec(i, pred, dec):
        return {"image_id": i, "csv_row": {"image_id": i, "prediction": pred, "decision": dec},
                "A2_diagnosis": {"predicted_class": pred}}
    records = [rec("A", "nv", "AUTO_TRIAGE"), rec("B", "mel", "AUTO_TRIAGE"),
               rec("C", "nv", "REFER"), rec("D", "bcc", "RE_IMAGE")]
    labels = {"A": "nv", "B": "nv", "C": "mel", "D": "bcc"}
    rep = mod.build_report(records, labels)
    assert rep["n"] == 4 and rep["decisions"] == {"AUTO_TRIAGE": 2, "REFER": 1, "RE_IMAGE": 1}
    assert rep["auto_triage"] == {"n": 2, "correct": 1, "incorrect": 1}
    assert rep["accuracy"] == 0.5  # A and D correct overall
    assert rep["per_class_errors"]["nv"]["errors"] == 1
    # invalid decision / duplicate id are hard failures, not silent passes
    try:
        mod.build_report([rec("A", "nv", "MAYBE")], labels)
        raise AssertionError("bad decision must fail")
    except AssertionError as e:
        assert "MAYBE" in str(e)


if __name__ == "__main__":
    test_all_fields_present()
    test_each_field_missing()
    test_all_missing_is_unknown()
    test_default_prior_loads_and_pipeline_wires_in()
    test_level2_report_math()
    print("all A4 context + Level 2 reporting tests passed")
