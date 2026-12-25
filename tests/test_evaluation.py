import numpy as np
import pytest

from survprivacy.attacks.evaluation import OperatingPoint, tpr_at_fpr


def test_threshold_is_the_highest_nonmember_score_still_allowed():
    nonmembers = np.arange(100.0)  # at 2% FPR, only 98 and 99 may be flagged
    point = tpr_at_fpr(np.array([97.0, 97.5, 98.0, 200.0]), nonmembers, 0.02)
    assert point == OperatingPoint(tpr=0.75, fpr=0.02, n_members=4, n_nonmembers=100)


@pytest.mark.parametrize("target", [0.001, 0.01, 0.07, 0.29, 0.5])
@pytest.mark.parametrize("decimals", [1, 8])
def test_realised_fpr_never_exceeds_the_target(target, decimals):
    scores = np.random.default_rng(3).normal(size=5000).round(decimals)  # with ties
    assert tpr_at_fpr(scores, scores, target).fpr <= target


def test_too_few_nonmembers_is_not_resolvable():
    point = tpr_at_fpr(np.ones(10), np.zeros(999), 0.001)
    assert point.tpr is None
    assert point.n_nonmembers == 999
    assert tpr_at_fpr(np.ones(10), np.zeros(1000), 0.001).tpr == 1


def test_no_member_is_not_resolvable():
    assert tpr_at_fpr(np.array([]), np.zeros(1000), 0.01).tpr is None


def test_constant_signal_flags_nobody():
    assert tpr_at_fpr(np.zeros(50), np.zeros(1000), 0.01).tpr == 0


def test_allowing_every_false_positive_flags_everyone():
    assert tpr_at_fpr(np.zeros(5), np.ones(10), 1.0).tpr == 1
