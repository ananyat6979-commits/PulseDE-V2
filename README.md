# PulseDE v2.0: Real-Time Financial Sentiment Intelligence

> **Three-model FinBERT ensemble · Temperature scaling · TimescaleDB hypertables · Kafka · FastAPI WebSocket · Prefect · Drift detection · MLflow · Streamlit**

[![CI](https://github.com/ananyat6979-commits/PulseDE-V2/actions/workflows/ci.yml/badge.svg)](https://github.com/ananyat6979-commits/PulseDE-V2/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue)](https://www.python.org)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

---

## What is PulseDE?

PulseDE is a financial-news sentiment prototype. The full-stack implementation includes ingestion, a three-model FinBERT ensemble, uncertainty estimation, TimescaleDB persistence, a Streamlit dashboard, and a FastAPI/WebSocket API. Lite mode uses SQLite for a smaller local setup.

On 2,388 labelled posts that none of its models was trained on, the ensemble reads 77.8% correctly. The best single model reads 75.0%, and always answering neutral gives 65.6%. [BENCHMARKS.md](BENCHMARKS.md) has the method and its limits. The path from Kafka to the database has not been measured under load.

---

## Repository structure

```
PulseDE/
├── .github/workflows/ci.yml          # Lint → type → test → security → Docker
├── config/
│   └── settings.py                   # Pydantic v2 Settings (all validated, all typed)
├── infra/
│   ├── db/init.sql                   # CREATE EXTENSION timescaledb (runs on first start)
│   ├── grafana/provisioning/         # Grafana datasource + dashboard JSON
│   ├── docker-compose.yml            # 11-service full stack
│   └── prometheus.yml                # Prometheus scrape config
├── src/
│   ├── ingestion/
│   │   ├── schema.py                 # Domain types + Avro schemas (RawArticle, SentimentResult)
│   │   ├── news_fetcher.py           # Multi-source + SimHash dedup + Redis 24h window
│   │   └── kafka_producer.py         # acks=all · idempotent · DLQ · Prometheus metrics
│   ├── ml/
│   │   ├── ensemble.py               # 3-model FinBERT + temperature scaling + unsure mark
│   │   ├── feature_engineering.py    # NER · tickers · sectors · hedge · negation · FLS · ZSC
│   │   ├── public_benchmark.py       # Scores the ensemble on a public labelled set
│   │   └── evaluator.py              # ECE · Brier · PR-AUC · MCC · Kappa · reliability diagram
│   ├── storage/
│   │   ├── timescale_writer.py       # Hypertable · continuous agg · bulk insert · queries
│   │   └── redis_cache.py            # Sorted set · pub/sub · ticker summaries · rate limit
│   ├── processing/
│   │   └── kafka_consumer.py         # Batch consumer → ML → DB → commit (at-least-once)
│   ├── serving/
│   │   └── api.py                    # FastAPI REST + WebSocket · JWT · rate limit · CORS
│   ├── monitoring/
│   │   └── drift_detector.py         # PSI · chi-squared · Jensen-Shannon · Prometheus gauges
│   ├── orchestration/
│   │   └── pipeline.py               # Prefect 2 flows: fetch (5 min) + drift check (1 h)
│   └── dashboard/
│       ├── streamlit_app.py          # Full page: filters · REST + WebSocket feed
│       ├── streamlit_lite.py         # Same page read from SQLite
│       └── page.py · parts.py        # Shared listing and charts
├── tests/
│   ├── unit/test_ml.py               # 40+ unit tests — no infra deps, fully mocked NER/ZSC
│   └── integration/                  # Ticker lookup against a real TimescaleDB and Redis
├── Dockerfile                        # Multi-stage: base → api / consumer / dashboard
├── pyproject.toml                    # deps · ruff · mypy · pytest config (replaces 4 files)
├── .env.example                      # All env vars documented, copy to .env
└── .gitignore                        # Blocks .env, __pycache__, *.pt, mlruns/
```

---

## Why this model stack?

| Model | Weight | What it is |
|---|---|---|
| `ProsusAI/finbert` | 50% | BERT trained further on financial text, then fine-tuned on Financial PhraseBank |
| `yiyanghkust/finbert-tone` | 30% | A second FinBERT, fine-tuned on 10,000 labelled sentences from analyst reports |
| `mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis` | 20% | A smaller and faster RoBERTa, fine-tuned on Financial PhraseBank |

**Why three models.** Together they are 2.8 points more accurate than the best one alone (95% interval 1.5 to 4.1). Their combined probabilities are also closer to the truth: the calibration error is 0.044, while the single models are between 0.104 and 0.225. The weights were picked by hand. Fitting them on 1,000 other labelled posts gives 48%, 30% and 22%, so they stayed.

**Why the unsure mark uses the combined answer.** The first version ran the first model ten more times with dropout (Gal & Ghahramani, 2016) and marked mixed results. That took about five times as long as the three models together, and it found wrong readings less well than the entropy of their combined probabilities (AUROC 0.67 against 0.74). Its limit of 0.15 also marked 99.6% of the posts. The mark now covers 18% of them. Marked readings are right 55% of the time and the others 83%.

**Why temperature scaling.** One number, fitted on labelled text, softens probabilities that are too sure of themselves. On 1,000 labelled posts it comes out at 1.28, which moves the calibration error on the others from 0.044 to 0.029. The default stays at 1, because posts are not the news articles this pipeline reads.

---

## Evaluation metrics and why each one

| Metric | Why it's here |
|---|---|
| **Macro F1** | Equal weight to all three classes regardless of frequency. Primary leaderboard metric. Accuracy would flatter a model that always predicts "neutral". |
| **Per-class PR-AUC** | Precision-recall area under the curve; better than ROC-AUC under class imbalance. Measures the model's utility across all classification thresholds. |
| **MCC** | Matthews Correlation Coefficient: the only single-number metric that uses all four cells of a binary confusion matrix. Robust to imbalance. |
| **ECE (15-bin)** | Expected Calibration Error: measures whether confidence = accuracy. Must be < 0.05 before deployment. Models that say "90% confident" but are right 60% of the time destroy downstream calibration-dependent decisions. |
| **Brier Score** | Proper scoring rule for probabilistic output: penalises confident wrong predictions. Equivalent to mean squared error on probabilities. |
| **Cohen's Kappa** | Agreement above chance: interoperability with labelling agreements and peer-reviewed benchmarks. |
| **PSI (drift)** | Population Stability Index on confidence scores. Industry-standard drift metric for production ML systems: < 0.1 stable, 0.1–0.2 investigate, > 0.2 retrain. |
| **Jensen-Shannon divergence (drift)** | Symmetric version of KL divergence on prediction distributions. Bounded in [0, 1], interpretable, catches distribution shift that PSI misses. |

---

## Getting started

### Prerequisites

- Docker + Docker Compose v2
- 8 GB RAM (three FinBERT models in memory)
- NewsAPI key (free at newsapi.org: 100 requests/day on free tier)

### 1. Clone and configure

```bash
git clone https://github.com/ananyat6979-commits/PulseDE-V2.git
cd PulseDE-V2
cp .env.example .env
# Edit .env: set NEWS_API_KEY, and API_SECRET_KEY to the output of: openssl rand -hex 32
```

### 2. Start the full stack

```bash
docker compose -f infra/docker-compose.yml up -d
```

TimescaleDB schema bootstraps automatically on first run. Model weights download on first API startup (~2 GB, cached in the Docker layer).

### 3. Run the pipeline

```bash
# One-shot fetch + publish
python -m src.orchestration.pipeline

# Scheduled (every 5 min) via Prefect
prefect deployment build src/orchestration/pipeline.py:fetch_news_flow \
  -n pulsede-fetch --interval 300
prefect deployment apply fetch_news_flow-deployment.yaml
prefect agent start -q default
```

### 4. Access the services

| Service | URL | Credentials |
|---|---|---|
| Streamlit dashboard | http://localhost:8501 | — |
| FastAPI docs | http://localhost:8080/docs | Bearer token from `python -m src.serving.auth` |
| MLflow UI | http://localhost:5000 | — |
| Grafana | http://localhost:3000 | admin / pulsede |
| Prefect UI | http://localhost:4200 | — |
| Prometheus | http://localhost:9090 | — |

### 5. Local development (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Start only infra services
docker compose -f infra/docker-compose.yml up kafka timescaledb redis mlflow -d

# Run components individually
python -m src.serving.api                        # FastAPI on :8080
python -m src.orchestration.pipeline             # fetch once
streamlit run src/dashboard/streamlit_app.py     # dashboard on :8501
```

---

## MLOps workflows

### Temperature calibration

```python
from src.ml.ensemble import SentimentEnsemble
import numpy as np

ensemble = SentimentEnsemble()
logits = np.load("calibration_logits.npy")   # (N, 3) log of the ensemble's probabilities
labels = np.load("calibration_labels.npy")   # (N,) int class labels
T = ensemble.calibrate_temperature(logits, labels)
# Update ML_TEMPERATURE=T in .env and restart the consumer
```

### Evaluation

```python
from src.ml.evaluator import evaluate, log_to_mlflow
import numpy as np

report = evaluate(y_true, y_pred, y_proba, per_model_preds, uncertainties, latencies_ms)
print(f"Macro F1:  {report.macro_f1:.4f}")
print(f"ECE:       {report.calibration.ece:.4f}")
print(f"Brier:     {report.calibration.brier_score:.4f}")
print(f"MCC:       {report.mcc:.4f}")
log_to_mlflow(report)
```

### Drift monitoring

Drift is checked every hour automatically via the `pulsede-drift-check` Prefect flow.
Alerts surface in three places:
- Prometheus gauge `pulsede_psi_confidence` (scrape → Grafana alert)
- MLflow run tag `drift_alert` on the active experiment run
- Structured log with `level=WARNING`

---



## Architecture decision record

| Decision | Choice | Rejected | Rationale |
|---|---|---|---|
| Sentiment model | 3-model ensemble | Single FinBERT, VADER, TextBlob | 2.8 points more accurate than the best single model on 2,388 labelled posts (95% interval 1.5 to 4.1). VADER and TextBlob were not tested. |
| Uncertainty | Entropy of the combined probabilities | MC Dropout (T=10), conformal prediction | Finds wrong readings better than ten dropout runs did, and needs no extra run. Conformal prediction was not tested. |
| Calibration | Temperature scaling | Platt scaling, isotonic regression | Single parameter; provably doesn't degrade accuracy; no overfitting risk on small calibration set. |
| Deduplication | SimHash + Redis | Bloom filter, DB UNIQUE constraint | Catches reworded duplicates (Hamming < 4) that exact-hash misses. Redis TTL gives automatic window expiry. |
| Stream broker | Kafka 3.7 (KRaft) | RabbitMQ, Pulsar, Redis Streams | Best throughput for ordered, durable, exactly-once financial event streams. KRaft removes ZooKeeper dependency. |
| Time-series store | TimescaleDB | InfluxDB, ClickHouse, plain Postgres | Full SQL + hypertables + continuous aggregates + compression. Native Postgres wire protocol means all existing tooling works. |
| Orchestration | Prefect 2 | Airflow, Dagster, cron | Pythonic DAG definition; per-task retry; built-in UI; zero-config local mode; Docker worker support. |
| Drift detection | PSI + chi² + JS | Evidently full suite | Three complementary tests with clear thresholds. No framework lock-in. Runs in the existing Python environment. |
| API framework | FastAPI | Flask, Django | Async-native; WebSocket; automatic OpenAPI; Pydantic v2 integration; sub-millisecond overhead. |
| Packaging | pyproject.toml + ruff | setup.py + Black + flake8 + isort | PEP 517/518 standard; ruff replaces four tools and runs 10–100× faster. |

---

## Running modes

### Production (full stack)
Requires Docker. All 11 services running. This is the real system.
```bash
docker compose -f infra/docker-compose.yml up -d
python -m src.orchestration.pipeline
streamlit run src/dashboard/streamlit_app.py
```

### Development lite (no Docker)
For laptops without Docker or for rapid iteration.
Trades infrastructure fidelity for zero-dependency startup.
The ML core (ensemble, uncertainty, evaluation, drift) is identical.
Infrastructure differences are documented below.

```bash
python run_lite.py
streamlit run src/dashboard/streamlit_lite.py
```

| Component | Production | Lite mode |
|---|---|---|
| Message queue | Kafka (at-least-once, duplicates removed on write) | Direct function call |
| Persistence | TimescaleDB hypertable | SQLite |
| Cache | Redis sorted set + pub/sub | In-memory dict |
| Deduplication | SimHash + Redis 24h window | In-memory hash set |
| Orchestration | Prefect 2 flows with retry | Direct python call |
| NER model | dslim/bert-base-NER (live) | Mocked (keyword fallback) |
| Market impact | MNLI zero-shot (live) | Mocked (keyword only) |

The ML ensemble architecture, evaluation metrics, feature engineering logic, drift detection, and API schema are identical in both modes.

---

## What has been measured

2,388 posts from the validation part of [Twitter Financial News](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment), scored on 22 December 2026:

| | Accuracy | Macro F1 | Calibration error |
|---|---|---|---|
| Always neutral | 65.6% | 0.264 |  |
| `ProsusAI/finbert` | 72.5% | 0.668 | 0.104 |
| `yiyanghkust/finbert-tone` | 74.8% | 0.661 | 0.223 |
| `mrm8488/distilroberta-…` | 75.0% | 0.706 | 0.225 |
| **The three combined** | 77.8% | 0.724 | 0.044 |

These are short posts, many of them a headline with a link. Longer news text has not been scored.
`python -m src.ml.public_benchmark` repeats the run and writes [the result file](docs/public_benchmark.json).

Earlier figures on this page (86.7% accuracy, 149 ms latency) came from partly random inputs and are withdrawn.
[BENCHMARKS.md](BENCHMARKS.md) explains why and lists what still has to be measured.

---

## The dashboard

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/dashboard-dark.png">
  <img src="docs/screenshots/dashboard-light.png" alt="The dashboard listing 15 demo headlines, with one marked unsure at the top and a bar for each headline showing its negative and positive share">
</picture>

A lite-mode run on 22 December 2026 with the 15 headlines written for the demo. Two readings differ from the label
written beside the headline. One of them, a possible rate cut read as 72% negative, is marked unsure. The other, the
Federal Reserve rate hikes read as 92% positive, is not.

Both modes draw the same page. It opens with a count of the readings, then lists the headlines marked unsure so that
a person can read them first. Every headline has one bar: the negative share runs left from the centre line, the
positive share runs right, and neutral is the space left over.

The page also counts positive and negative headlines per hour (full mode) and per ticker. A headline is marked unsure
when the three models' combined probabilities are spread too evenly over the three readings.

---

## Papers this system builds on

1. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models.* arXiv:1908.10063
2. Gal, Y. & Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML 2016.
3. Guo, C. et al. (2017). *On Calibration of Modern Neural Networks.* ICML 2017.
4. Lakshminarayanan, B. et al. (2017). *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.* NeurIPS 2017.
5. Malo, P. et al. (2014). *Good Debt or Bad Debt: Detecting Semantic Orientations in Economic Texts.* JASIST 2014. (Financial PhraseBank benchmark dataset)
6. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019.

---

## License

Code: MIT, see [LICENSE](LICENSE). The models and the benchmark posts are downloaded from Hugging Face and stay under their own terms.
The dashboard's font, Libre Franklin, is under the [SIL Open Font License](src/dashboard/static/OFL.txt).
