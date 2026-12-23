# PulseDE v2.0: What Has Been Measured

## Accuracy on labelled posts

> Recorded on 22 December 2026, CPU only, Python 3.11. 2,388 posts from the validation part of
> [Twitter Financial News](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) (MIT licence).

Two of the three models were fine-tuned on Financial PhraseBank, the usual test set for this task, so a score on it
would flatter them. Their model cards name no training on the posts used here.

| Reader | Accuracy | Macro F1 | MCC | Calibration error (ECE) | Brier score |
|---|---|---|---|---|---|
| Always neutral | 65.6% | 0.264 | 0.000 |  | 0.229 |
| `ProsusAI/finbert` | 72.5% | 0.668 | 0.505 | 0.104 | 0.135 |
| `yiyanghkust/finbert-tone` | 74.8% | 0.661 | 0.484 | 0.223 | 0.156 |
| `mrm8488/distilroberta-…` | 75.0% | 0.706 | 0.563 | 0.225 | 0.154 |
| **The three combined** | 77.8% | 0.724 | 0.583 | 0.044 | 0.107 |
| The three combined, temperature 1.28 | 77.8% | 0.724 | 0.583 | 0.029 | 0.107 |

- The ensemble is 2.8 points more accurate than the best single model (95% bootstrap interval 1.5 to 4.1) and its
  macro F1 is 0.018 higher (0.002 to 0.033).
- All three models agree on 62% of the posts. The reading is right 88% of the time there and 61% of the time elsewhere.
- Fitting the weights on 1,000 posts from the training part gives 48%, 30% and 22%, close to the 50%, 30% and 20%
  picked by hand. The temperature in the last row was fitted on the same 1,000 posts.

## The unsure mark

The mark should point at wrong readings. AUROC is the chance that a wrong reading gets a higher uncertainty than a
right one, so 0.5 is guessing. In this table each method marks the fifth of the posts it is least sure of.

| Uncertainty | AUROC | Right when marked | Right when not | Extra model runs |
|---|---|---|---|---|
| Ten dropout runs of the first model, used until December 2026 | 0.669 | 63.8% | 81.3% | 10 |
| Entropy of the combined probabilities, used now | 0.739 | 54.2% | 83.7% | 0 |

The difference in AUROC is 0.070 (95% interval 0.049 to 0.090). The dropout runs took 344 ms per post and the three
models together 55 ms, on 4 CPU threads.

The old limit of 0.15 marked 99.6% of the posts. The new one, 0.665, marks the least certain fifth of 1,000 training
posts. On the 2,388 test posts it marks 17.9%. Of those 54.6% are right, and of the rest 82.8%.

## Limits

- The posts are short, and many are a headline with a link. Longer news text may score differently.
- The labels are the dataset author's and were not checked again.
- Two thirds of the posts are neutral, so compare every accuracy with the first row.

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

## Speed of the lite mode

> Recorded on 8 May 2026 on a Windows laptop, CPU only, Python 3.11 (SQLite, no Docker), with 15 hand-written demo
> headlines. This describes one machine and includes the dropout runs that the project no longer makes.

| What | Value | Conditions |
|---|---|---|
| Model loading, first run with download | 127.8 s | about 2 GB of weights |
| Model loading, weights cached | 12.5 s | |
| Inference and feature extraction, 15 articles | 46.74 s | T=10 dropout passes, three models |
| Throughput | 0.3 articles/s | same run |
| Throughput with fewer dropout passes | 0.3 to 1.8 articles/s | T=3 and T=5, varied between runs |
| Average ensemble confidence | 0.897 | 15 articles |

## Sentiment examples with confidence (the same run, uncertainty from ten dropout runs)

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

1. Accuracy on whole news articles.
2. Latency from Kafka to the database on the full stack.
3. GPU throughput.
4. Drift on data whose distribution really changes.

## Reproduce

```bash
python -m src.ml.public_benchmark   # labelled posts, about 20 minutes on 4 CPU threads
python run_lite.py                  # demo headlines
```
