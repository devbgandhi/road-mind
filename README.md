# Road Mind: LA freeway speed forecasting with graph neural networks

Predicts freeway speeds 15, 30 and 60 minutes ahead at 207 sensors in Los Angeles, and serves the forecasts through an API and a live map.

<!-- SCREENSHOT -->

## Why a graph model?

Traffic follows the clock: weekday rush hours look alike. It also spreads along roads: when one stretch jams, cars back up into the stretch behind it a few minutes later. A model that looks at each sensor alone can't see that coming.

This project compares three models, each adding one kind of information:

| Model | Knows the time of week | Sees the last hour | Sees other sensors |
|---|---|---|---|
| Historical average | yes | no | no |
| LSTM | yes | yes | no |
| Graph WaveNet | yes | yes | yes |

Graph WaveNet uses the known road network and also learns a second graph from the data, so it can find links between sensors that the road map misses.

## Results

<!-- RESULTS -->
Training is in progress; results will be added here.
<!-- /RESULTS -->

Published results on the same dataset and split, from Table 2 of the [Graph WaveNet paper](https://arxiv.org/abs/1906.00121):

| Model | MAE @15 | MAE @30 | MAE @60 | RMSE @60 | MAPE @60 (%) |
|---|---|---|---|---|---|
| FC-LSTM | 3.44 | 3.77 | 4.37 | 8.69 | 13.20 |
| DCRNN | 2.77 | 3.15 | 3.60 | 7.60 | 10.50 |
| Graph WaveNet | 2.69 | 3.07 | 3.53 | 7.37 | 10.01 |

## How it works

```mermaid
flowchart LR
    A[METR-LA speeds<br/>and road graph] --> B[Preprocess<br/>split by time, scale]
    B --> C[Train 3 models]
    C --> D[(MLflow<br/>runs and registry)]
    C --> E[Evaluate<br/>pick best on validation]
    E --> F[FastAPI]
    F --> G[Streamlit map]
```

**Dataset:** [METR-LA](https://github.com/liyaguang/DCRNN), four months of speeds recorded every 5 minutes in 2012. Each model sees one hour and predicts the next.

**Choices that keep the results honest:**
- **Split by time, never shuffled:** the first 70% is for training, the next 10% for validation and the last 20% for testing. Shuffling would let a model train on 5:05 pm and be tested on 5:00 pm the same day.
- **Missing readings are skipped:** the data stores an offline sensor as 0 mph. Counting those would punish correct predictions.
- **Scaling uses training data only,** so nothing about the future leaks in.
- **The best model is chosen on validation data,** so the test score stays a fair estimate.

## Run it

Needs Python 3.11 or newer.

```bash
python3 -m venv .venv && source .venv/bin/activate
make install
make data        # download and preprocess METR-LA
make train       # train all three models
make evaluate    # results table, figures, export the best model
make api         # http://localhost:8000/docs
make dashboard   # http://localhost:8501 (in a second terminal)
make test
```

Training uses an NVIDIA or Apple GPU if there is one. For a free GPU, use [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb). To compare runs, start `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

**Docker** (after `make data`, `make train` and `make evaluate`):

```bash
docker compose up --build
```

**Example request:**

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"sensor_ids": ["773869"], "timestamp": "2012-06-13T17:00:00"}'
```

## Limitations and next steps

- **The data is from 2012** and the "live" feed is a replay of the test period. Next: live Caltrans PeMS data for Sacramento.
- **The model doesn't know about crashes, weather or events** until speeds start to change.
- **Nothing retrains automatically.** Next: scheduled retraining that only ships a model if it beats the current one, plus drift monitoring.

## References

- Li et al., [Diffusion Convolutional Recurrent Neural Network](https://arxiv.org/abs/1707.01926), ICLR 2018 (dataset and DCRNN)
- Wu et al., [Graph WaveNet for Deep Spatial-Temporal Graph Modeling](https://arxiv.org/abs/1906.00121), IJCAI 2019
