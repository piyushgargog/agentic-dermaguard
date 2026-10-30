"""Dempster-Shafer evidence fusion: mass conservation, conflict behaviour, missing sources."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from dermaguard.evidence import EvidenceFusion, bba, combine
from dermaguard.uncertainty import decompose

R = {"A2": 0.9, "A3": 0.4, "A4": 0.5}


def test_masses_sum_to_one():
    for s in (0.0, 0.3, 1.0):
        assert sum(bba(s, 0.7)) == pytest.approx(1.0)
    m, _ = combine(bba(0.8, 0.9), bba(0.6, 0.4))
    assert sum(m) == pytest.approx(1.0)


def test_agreement_has_low_conflict_contradiction_high():
    f = EvidenceFusion(R)
    agree = f.fuse(0.9, {"suspicion_level": "HIGH", "suspicion_score": 0.9}, {"risk_indicator": "HIGH", "risk_score": 0.9})
    clash = f.fuse(0.02, {"suspicion_level": "HIGH", "suspicion_score": 0.98}, {"risk_indicator": "HIGH", "risk_score": 0.95})
    assert agree["conflict"] < 0.2 < clash["conflict"]
    assert clash["pairwise_conflict"]["A2-A3"] > clash["pairwise_conflict"]["A3-A4"]


def test_missing_or_unreliable_sources_are_ignorance_not_evidence():
    f = EvidenceFusion(R)
    out = f.fuse(0.3, {"suspicion_level": "UNKNOWN", "suspicion_score": None}, None)
    assert out["sources"]["A3"]["m_unknown"] == 1.0 and out["sources"]["A4"]["m_unknown"] == 1.0
    assert out["conflict"] == 0.0
    assert out["belief_high_risk"] == pytest.approx(0.9 * 0.3)


def test_uncertainty_decomposition():
    same = decompose([[0.7, 0.3], [0.7, 0.3]])
    split = decompose([[0.99, 0.01], [0.01, 0.99]])
    assert same["epistemic"] == pytest.approx(0.0, abs=1e-6)
    assert split["epistemic"] > 0.5 and split["aleatoric"] < 0.1
