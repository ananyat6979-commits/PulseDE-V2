"""Score the ensemble on labelled posts that none of its three models was trained on.

    python -m src.ml.public_benchmark

The posts are zeroshot/twitter-financial-news-sentiment (MIT licence). Two of the three models were
trained on Financial PhraseBank, so a score on that set would flatter them.
The limit for the unsure mark, the temperature and the fitted weights come from training rows. Every
score is on the validation rows.
"""

from __future__ import annotations

import csv
import json
import logging
import random
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import f1_score, roc_auc_score

from config.settings import settings
from src.ml.ensemble import SentimentEnsemble
from src.ml.evaluator import CLASS_NAMES, evaluate

logger = logging.getLogger(__name__)

DATASET = "zeroshot/twitter-financial-news-sentiment"
REVISION = "ccbe24de388e287beb92dd393a335c376b350ac3"
LABELS = {"0": "negative", "1": "positive", "2": "neutral"}  # bearish, bullish, neutral
FIT_ROWS = 1000
MARKED_SHARE = 0.2
OUT = Path("docs/public_benchmark.json")


def load_split(name: str, sample: int | None = None) -> tuple[list[str], np.ndarray]:
    path = hf_hub_download(DATASET, f"sent_{name}.csv", repo_type="dataset", revision=REVISION)
    with open(path, encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    if sample is not None:
        rows = random.Random(0).sample(rows, sample)
    labels = [CLASS_NAMES.index(LABELS[r["label"]]) for r in rows]
    return [r["text"] for r in rows], np.array(labels)


def in_batches(texts: list[str], run: Callable[[list[str]], Iterable[Any]]) -> list[Any]:
    """Run on batches of similar length, which need less padding, and restore the order."""
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    outputs: list[Any] = [None] * len(texts)
    for start in range(0, len(order), settings.ml.batch_size):
        batch = order[start : start + settings.ml.batch_size]
        for i, output in zip(batch, run([texts[i] for i in batch])):
            outputs[i] = output
    return outputs


def combined(outputs: list[Any]) -> np.ndarray:
    return np.array([[o[f"{name}_prob"] for name in CLASS_NAMES] for o in outputs])


def alone(outputs: list[Any], member: int) -> np.ndarray:
    rows = [o["model_predictions"][member] for o in outputs]
    return np.array([[p.positive_prob, p.negative_prob, p.neutral_prob] for p in rows])


def fitted_weights(members: list[np.ndarray], truth: np.ndarray) -> list[float]:
    """The weights that give the true labels the highest likelihood."""
    on_truth = np.stack([proba[np.arange(len(truth)), truth] for proba in members], axis=1)

    def loss(z: np.ndarray) -> float:
        return float(-np.log(on_truth @ softmax(z) + 1e-9).mean())

    best = minimize(loss, np.zeros(len(members)), method="Nelder-Mead").x
    return [round(float(w), 2) for w in softmax(best)]


def finds_mistakes(uncertainty: np.ndarray, wrong: np.ndarray, limit: float) -> dict[str, float]:
    """How well an uncertainty score separates the wrong readings from the right ones."""
    marked = uncertainty > limit
    return {
        "auroc": round(float(roc_auc_score(wrong, uncertainty)), 3),
        "limit": round(limit, 3),
        "marked_share": round(float(marked.mean()), 3),
        "accuracy_marked": round(float(1 - wrong[marked].mean()), 3),
        "accuracy_rest": round(float(1 - wrong[~marked].mean()), 3),
    }


def interval(difference: Callable[[np.ndarray], float], n: int) -> dict[str, float]:
    """A difference measured on the same posts, with its 95% bootstrap interval."""
    rng = np.random.default_rng(0)
    draws = [difference(rng.integers(0, n, n)) for _ in range(1000)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return {
        "value": round(difference(np.arange(n)), 3),
        "low": round(float(low), 3),
        "high": round(float(high), 3),
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    torch.manual_seed(0)
    ensemble = SentimentEnsemble()

    fit_texts, fit_truth = load_split("train", FIT_ROWS)
    fit_outputs = in_batches(fit_texts, ensemble.predict)
    limit = float(np.quantile([o["uncertainty"] for o in fit_outputs], 1 - MARKED_SHARE))

    texts, truth = load_split("valid")
    n = len(texts)
    started = time.perf_counter()
    outputs = in_batches(texts, ensemble.predict)
    plain_seconds = time.perf_counter() - started
    started = time.perf_counter()
    dropout = np.array(in_batches(texts, ensemble._mc_dropout_uncertainty))
    dropout_seconds = time.perf_counter() - started

    entropy = np.array([o["uncertainty"] for o in outputs])
    probabilities = {"always neutral": np.tile([0.0, 0.0, 1.0], (n, 1))}
    members = [member.model_name for member in outputs[0]["model_predictions"]]
    for m, name in enumerate(members):
        probabilities[name] = alone(outputs, m)
    probabilities["ensemble"] = combined(outputs)
    temperature = ensemble.calibrate_temperature(np.log(combined(fit_outputs) + 1e-9), fit_truth)
    probabilities["ensemble, fitted temperature"] = ensemble._softmax(
        np.log(probabilities["ensemble"] + 1e-9) / temperature
    )

    scores = {}
    for name, proba in probabilities.items():
        report = evaluate(truth, proba.argmax(axis=1), proba, [], entropy, np.zeros(n))
        scores[name] = {
            "accuracy": round(report.accuracy, 3),
            "macro_f1": round(report.macro_f1, 3),
            "mcc": round(report.mcc, 3),
            "ece": round(report.calibration.ece, 3),
            "brier": round(report.calibration.brier_score, 3),
        }
    readings = {name: proba.argmax(axis=1) for name, proba in probabilities.items()}
    best = max(members, key=lambda name: (readings[name] == truth).mean())
    ours, theirs = readings["ensemble"], readings[best]
    wrong = ours != truth
    agree = np.all([readings[name] == theirs for name in members], axis=0)

    def accuracy_gain(rows: np.ndarray) -> float:
        return float((ours == truth)[rows].mean() - (theirs == truth)[rows].mean())

    def f1_gain(rows: np.ndarray) -> float:
        first, second = (
            f1_score(truth[rows], reading[rows], average="macro") for reading in (ours, theirs)
        )
        return float(first - second)

    def auroc_gain(rows: np.ndarray) -> float:
        first, second = (roc_auc_score(wrong[rows], u[rows]) for u in (entropy, dropout))
        return float(first - second)

    result = {
        "dataset": DATASET,
        "revision": REVISION,
        "labels": {name: int((truth == i).sum()) for i, name in enumerate(CLASS_NAMES)},
        "scores": scores,
        "fitted_temperature": round(temperature, 3),
        "fitted_weights": fitted_weights(
            [alone(fit_outputs, m) for m in range(len(members))], fit_truth
        ),
        "ensemble_minus_best_single_model": {
            "model": best,
            "accuracy": interval(accuracy_gain, n),
            "macro_f1": interval(f1_gain, n),
        },
        "when_all_three_models_agree": {
            "share": round(float(agree.mean()), 3),
            "accuracy": round(float(1 - wrong[agree].mean()), 3),
            "accuracy_otherwise": round(float(1 - wrong[~agree].mean()), 3),
        },
        "unsure_mark": finds_mistakes(entropy, wrong, limit),
        "marking_the_least_sure_fifth": {
            name: finds_mistakes(u, wrong, float(np.quantile(u, 1 - MARKED_SHARE)))
            for name, u in (("entropy", entropy), ("dropout", dropout))
        },
        "entropy_minus_dropout_auroc": interval(auroc_gain, n),
        "dropout_share_above_0.15": round(float((dropout > 0.15).mean()), 3),
        "milliseconds_per_post": {
            "three_models": round(plain_seconds * 1000 / n, 1),
            "dropout_runs": round(dropout_seconds * 1000 / n, 1),
            "cpu_threads": torch.get_num_threads(),
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    logger.info(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
