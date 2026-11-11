import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from eval_score import agreement, wilson


def test_wilson_gate_at_150():
    assert wilson(143, 150)[0] >= 0.90
    assert wilson(142, 150)[0] < 0.90


def test_agreement_perfect_and_chance():
    po, kappa, ac1 = agreement([(1, 1), (0, 0), (1, 1), (0, 0)])
    assert po == 1 and kappa == 1 and ac1 == 1
    po, kappa, _ = agreement([(1, 1), (1, 0), (0, 1), (0, 0)])
    assert po == 0.5 and kappa == 0


def test_kappa_paradox_is_why_ac1_is_reported():
    pairs = [(1, 1)] * 95 + [(1, 0)] * 3 + [(0, 1)] * 2
    po, kappa, ac1 = agreement(pairs)
    assert po == 0.95 and kappa < 0.1 and ac1 > 0.9
