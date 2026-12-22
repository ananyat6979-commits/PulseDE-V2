from __future__ import annotations

import numpy as np

from src.monitoring.drift_detector import DriftDetector, DriftReport

LABELS = ["positive", "negative", "neutral"]


def _check(reference: np.ndarray, current: np.ndarray) -> DriftReport:
    def parts(proba: np.ndarray) -> tuple[list[float], list[str], np.ndarray]:
        return proba.max(axis=1).tolist(), [LABELS[i] for i in proba.argmax(axis=1)], proba

    detector = DriftDetector()
    detector.set_reference(*parts(reference))
    return detector.check(*parts(current))


def _sample(alpha: list[float], n: int = 600, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet(alpha, n)


def test_identical_data_reports_no_drift() -> None:
    data = _sample([6, 3, 1])
    report = _check(data, data)
    assert (report.js_divergence, report.psi_confidence, report.chi2_pvalue) == (0, 0, 1)
    assert not report.is_drifting


def test_another_sample_of_the_same_kind_reports_no_drift() -> None:
    assert not _check(_sample([6, 3, 1]), _sample([6, 3, 1], seed=1)).is_drifting


def test_a_real_change_is_reported() -> None:
    report = _check(_sample([6, 3, 1]), _sample([1, 3, 6], seed=1))
    assert report.js_divergence > 0.1
    assert report.chi2_pvalue < 0.01


def test_one_single_label_in_both_windows_is_not_an_error() -> None:
    data = np.array([[0.9, 0.05, 0.05]] * 20)
    assert not _check(data, data).is_drifting
