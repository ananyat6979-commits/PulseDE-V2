"""Loads a tiny checkpoint laid out like finbert-tone, whose config has no model_type."""

import json
from pathlib import Path

import pytest
from transformers import BertConfig, BertForSequenceClassification

from src.ingestion.schema import Sentiment
from src.ml import ensemble

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "shares", "rose", "fell", "."]
LABELS = {0: "Neutral", 1: "Positive", 2: "Negative"}


def test_checkpoint_without_model_type_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "finbert-tone"
    config = BertConfig(
        vocab_size=len(WORDS),
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=1,
        intermediate_size=8,
        id2label=LABELS,
        label2id={name: index for index, name in LABELS.items()},
    )
    BertForSequenceClassification(config).save_pretrained(checkpoint)
    (checkpoint / "vocab.txt").write_text("\n".join(WORDS) + "\n", encoding="utf-8")
    saved = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    del saved["model_type"]
    (checkpoint / "config.json").write_text(json.dumps(saved), encoding="utf-8")

    name = str(checkpoint)
    labels = {
        "Neutral": Sentiment.NEUTRAL,
        "Positive": Sentiment.POSITIVE,
        "Negative": Sentiment.NEGATIVE,
    }
    monkeypatch.setitem(ensemble._LABEL_MAPS, name, labels)
    monkeypatch.setitem(ensemble._REVISIONS, name, "main")

    [scores] = ensemble._MCDropoutModel(name).predict(["Shares rose."])
    assert sum(scores.values()) == pytest.approx(1.0, abs=1e-4)
