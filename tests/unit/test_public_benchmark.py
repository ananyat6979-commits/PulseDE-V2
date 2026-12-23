"""The parts of the ensemble and its benchmark that need no model download."""

import numpy as np
import pytest

from src.ml.ensemble import SentimentEnsemble
from src.ml.public_benchmark import finds_mistakes, in_batches, interval

ANSWERS = {
    "clear": {"positive": 0.98, "negative": 0.01, "neutral": 0.01},
    "mixed": {"positive": 0.34, "negative": 0.33, "neutral": 0.33},
}


class FakeModel:
    name = "fake"

    def predict(self, texts: list[str], enable_dropout: bool = False) -> list[dict[str, float]]:
        assert not enable_dropout, "the pipeline must not pay for dropout runs"
        return [ANSWERS[text] for text in texts]


@pytest.fixture
def ensemble() -> SentimentEnsemble:
    bare = object.__new__(SentimentEnsemble)
    bare._models = [FakeModel(), FakeModel(), FakeModel()]  # type: ignore[list-item]
    bare._weights = np.array([0.5, 0.3, 0.2], dtype=np.float32)
    bare._temperature = 1.0
    return bare


def test_a_mixed_answer_is_marked_and_a_clear_one_is_not(ensemble: SentimentEnsemble) -> None:
    clear, mixed = ensemble.predict(["clear", "mixed"])
    assert clear["uncertainty"] == pytest.approx(0.102, abs=0.001)
    assert mixed["uncertainty"] == pytest.approx(1.0, abs=0.001)
    assert (clear["is_uncertain"], mixed["is_uncertain"]) == (False, True)


def test_calibration_recovers_a_known_temperature(ensemble: SentimentEnsemble) -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5000, 3)) * 9
    true = np.exp(logits / 3)
    labels = (rng.random((5000, 1)) > (true / true.sum(axis=1, keepdims=True)).cumsum(axis=1)).sum(
        axis=1
    )
    assert ensemble.calibrate_temperature(logits, labels) == pytest.approx(3.0, rel=0.1)


def test_batches_keep_the_order_of_the_posts() -> None:
    texts = ["x" * (i * 7 % 50) + str(i) for i in range(50)]
    assert in_batches(texts, lambda batch: [text.upper() for text in batch]) == [
        text.upper() for text in texts
    ]


def test_marked_posts_are_scored_apart_from_the_rest() -> None:
    uncertainty = np.array([0.1, 0.2, 0.8, 0.9])
    wrong = np.array([False, False, False, True])
    assert finds_mistakes(uncertainty, wrong, 0.5) == {
        "auroc": 1.0,
        "limit": 0.5,
        "marked_share": 0.5,
        "accuracy_marked": 0.5,
        "accuracy_rest": 1.0,
    }


def test_interval_holds_the_measured_difference() -> None:
    gain = np.array([1.0, 0.0, 0.0, -1.0, 1.0] * 40)
    result = interval(lambda rows: float(gain[rows].mean()), len(gain))
    assert result["value"] == pytest.approx(0.2)
    assert result["low"] < 0.2 < result["high"]
