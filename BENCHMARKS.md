# PulseDE v2.0: What Has Been Measured

> Recorded on 8 May 2026 on a Windows laptop, CPU only, Python 3.11, in lite mode (SQLite, no Docker).
> 15 hand-written demo headlines. This describes one machine. It is not a benchmark.

## Withdrawn figures

An earlier version of this page listed latency percentiles, accuracy, F1, MCC, calibration error, Brier score
and drift results. They are withdrawn:

- **Latency (149, 190 and 195 ms):** `run_lite.py` drew these from a random number generator. They were never measured.
  The measured total below works out at about 3.1 s per article.
- **Accuracy, F1, MCC, calibration error and Brier score:** the labels were partly random, and the headlines were
  written by hand with their own labels.
- **Drift:** both halves held the same demo headlines, and the detector compared label counts with
  average probabilities.

`run_lite.py` now times every headline and prints only measured values.

## Measured

| What | Value | Conditions |
|---|---|---|
| Model loading, first run with download | 127.8 s | about 2 GB of weights |
| Model loading, weights cached | 12.5 s | |
| Inference and feature extraction, 15 articles | 46.74 s | T=10 dropout passes, three models |
| Throughput | 0.3 articles/s | same run |
| Throughput with fewer dropout passes | 0.3 to 1.8 articles/s | T=3 and T=5, varied between runs |
| Average ensemble confidence | 0.897 | 15 articles |
| Average uncertainty, T=10 | 0.524 | all 15 above the 0.15 threshold |
| Average uncertainty, T=5 | 0.479 | 13 of 45 above a 0.55 threshold |

The 0.15 threshold flags everything on this sample and 0.55 was picked by hand, so neither is calibrated.

## Sentiment examples with confidence (model output, T=10)

| Headline | Predicted | Confidence | Uncertainty |
|---|---|---|---|
| Apple reports record quarterly revenue, beats estimates | positive | 0.952 | 0.588 |
| Tesla stock crashes 18% after Musk sells $5B in shares | negative | 0.682 | 0.729 |
| Goldman Sachs upgrades S&P 500 target, sees 15% upside | positive | 0.939 | 0.704 |
| Oil prices plunge on demand fears, energy stocks crater | negative | 0.973 | 0.285 |
| Recession fears mount as unemployment claims hit 2-year high | negative | 0.967 | 0.353 |
| Bitcoin crashes below $30k, crypto market loses $200B | negative | 0.952 | 0.403 |
| Meta reports earnings miss, advertising revenue disappoints | negative | 0.986 | 0.167 |
| Fed may possibly cut rates if inflation potentially cools | negative | 0.724 | 0.590 |
| AAPL MSFT NVDA all surge after strong tech sector earnings | positive | 0.943 | 0.527 |
| S&P 500 hits record high as economic data shows resilience | positive | 0.911 | 0.618 |

"Fed may possibly cut rates" was predicted negative, while its hand-written label is neutral.

## Not measured yet

1. Accuracy, macro F1 and calibration on a public labelled set such as Financial PhraseBank, with the three
   models checked for having been trained on it.
2. Whether the three-model ensemble beats the best single model.
3. Latency from Kafka to the database on the full stack.
4. GPU throughput.
5. Drift on data whose distribution really changes.

## Reproduce

```bash
ML_MC_DROPOUT_PASSES=10 python run_lite.py
```
