# mlops-bike-demand

**English** · [Español](README.es.md)

[![CI](https://github.com/edwinberbey/mlops-bike-demand/actions/workflows/ci.yml/badge.svg)](https://github.com/edwinberbey/mlops-bike-demand/actions/workflows/ci.yml)

End-to-end local MLOps pipeline: an hourly bike-demand model is served with FastAPI,
monitored week by week, and retrained by Airflow behind a champion/challenger gate.
Everything runs in Docker Compose (MLflow, Airflow 3, Postgres, API).

| | |
|---|---|
| **−68% out-of-sample error** | 2012 MAE: **56.2** bikes/hour with the retraining policy vs **174.6** for the never-retrained model. The policy was selected on 2011 and is reported on 2012. |
| **DAG = offline simulation** | `python -m bike.audit`: **100 of 100** weeks with identical decisions (MAE, trigger and promotion) between the Airflow DAG and the offline simulation that selected the policy. |
| **The gate matters** | 13 retrains in 2012, 12 promoted and 1 rejected. With a naive trigger, **40 of 96 challengers were worse** than the production model, and the gate blocked them. |

![Weekly MAE](docs/img/offline_mae.png)

## Architecture

```mermaid
flowchart TB
    subgraph Airflow["Airflow 3.3.1 — weekly DAG"]
        S[simulate] --> M[monitor] --> D[decide] --> B{branch}
        B -- retrain --> T[train_challenger] --> P[evaluate_and_promote]
        B -- no --> K[skip_retrain]
    end
    S -- "POST /predict" --> API[FastAPI<br/>serves @champion]
    S -- "prediction + actual" --> PG[(Postgres<br/>predictions, retrain_log)]
    M -- "MAE, WAPE, drift" --> ML[(MLflow<br/>tracking + registry)]
    M -.-> EV[Evidently<br/>HTML report]
    T -- "registers version" --> ML
    P -- "moves @champion" --> ML
    P -- "POST /reload" --> API
    API -- "loads models:/bike-demand/N" --> ML
```

| Service | Version | Role |
|---|---|---|
| MLflow | 3.18.0 | Tracking, Model Registry with the `@champion` alias, artifacts served by the server |
| Airflow | 3.3.1 (LocalExecutor) | Weekly DAG with `catchup`, branching and a retrain TaskGroup |
| FastAPI | 0.136.3 | `/predict`, `/health`, `/model-info`, `/reload` (token-protected) |
| Evidently | 0.7.23 | Weather data drift, as a diagnostic |
| Postgres | 16 | Backend for MLflow and Airflow, prediction and decision log |
| scikit-learn | 1.9.0 | RandomForest; models saved with **skops** (not pickle) |

All images (training, serving and CI) install the same `requirements/ml.lock`
(135 packages), resolved against Airflow's official constraints.

## How it works

**Data.** [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset),
hourly (Washington D.C., 2011–2012, 17,379 rows). Production is simulated week by week:
model v1 is trained on the first 3 weeks of January 2011, and from then on each new week
arrives at the API.

**Every Saturday, the DAG processes the week that just ended (W):**

1. `simulate`: sends W's hours to the API and stores prediction + actual value.
2. `monitor`: computes W's MAE and WAPE, plus weather drift against the training window of the model that served that week. Everything is logged to MLflow.
3. `decide`: retrains if **5 weeks** have passed since the last retrain attempt (promoted or not, so a rejected challenger also restarts the clock) or if **WAPE > 35%**.
4. `train_challenger`: trains on [W−3, W−1] and evaluates on W (no model has seen W).
5. `evaluate_and_promote`: if the challenger beats the champion's MAE on W by **≥ 5%**, it moves `@champion`, calls `/reload` and checks `/health` to confirm the API serves the new version.

**Operational guarantees.**

- **Idempotency.** Re-running a week doesn't re-predict with a model that already saw that week, duplicate MLflow runs, or register new challenger versions.
- **Rollback.** If `/reload` fails, the alias and the API revert to the previous version, and the task fails visibly.
- **Serving invariant.** Before predicting, `simulate` verifies that the API serves exactly the registry's `@champion`.
- **Single input contract.** Training and the API both use `features.to_model_input()`. Sending `"hr": 8` (an integer) in JSON doesn't break the model's `double` signature.
- **Audit.** `bike.audit` recomputes the policy offline and compares it week by week with what the DAG did.

## Results

The policy was selected on **2011** (weeks 4–51) and is reported on **2012** (weeks 52–103).
The selection rule was fixed before looking at the numbers.

| Policy (5% gate) | Retrains 2011 | MAE 2011 | Retrains 2012 | MAE 2012 |
|---|---|---|---|---|
| Static model (v1) | 0 | 91.6 | 0 | 174.6 |
| Always retrain | 48 | 34.5 | 52 | 51.1 |
| WAPE > 30% only | 12 | 39.5 | 9 | 56.9 |
| Every 5 weeks | 9 | 37.7 | 11 | 56.2 |
| **Every 5 weeks or WAPE > 35%** | **13** | **35.3** | **13** | **56.2** |

**Honest reading.** The hybrid policy won in 2011, but in 2012 it **ties** a simple
every-5-weeks schedule. What reduces error is **periodic retraining with a
champion/challenger gate**. The error-based trigger works as a safety net, with no
measurable gain on this dataset.

## Design decisions and trade-offs

- **WAPE instead of absolute MAE as the trigger.** Demand grows ~5x from January to summer. A threshold in bikes/hour fired in 96 of 101 weeks. WAPE (MAE / mean demand) is stable: ~26%, the same value v1 started with.
- **Drift as a diagnostic, not an alarm.** With a 3-week reference window, weather drift exceeded 50% in 5 of 5 weeks, including the week with the **lowest** error. It doesn't predict degradation, so it's reported but triggers nothing.
- **Baseline to compare against.** v1 on its holdout: MAE 13.9 vs 16.0 for an hour-and-workday mean (13% better). Training MAE (4.9) is optimistic by construction; OOB (9.7) is the honest estimate.
- **The API doesn't write to the database.** The caller stores the prediction log, so a Postgres outage doesn't take serving down.
- **Load by version, not by alias.** The API resolves `@champion` → `vN` and loads that exact version, so what it reports matches what it serves.
- **skops instead of pickle.** MLflow 3.18 uses it by default. Loading a model doesn't execute arbitrary code, and trusted types are declared explicitly.
- **v1 and v3 are the same model.** v3 was re-registered with the baseline and OOB metrics, and `@champion` was moved to v3 with the reason recorded on the version.

## Limitations

- **Observed weather, not forecasts.** A real production model would receive forecasts, so the metrics are optimistic.
- **Holidays.** A 3-week window can't learn annual seasonality. Around Christmas, WAPE goes above 90% (208% in December 2012).
- **Immediate labels.** The week's MAE is known as soon as it ends. With delayed labels, drift would have to act as a proxy.
- **A single trajectory.** Small differences between policies are within the noise.
- The dataset has missing hours: weeks have between 158 and 165 rows, not 168.

## How to run it

Requirements: Docker with Compose v2.14 or later and ~8 GB of RAM for Docker. On Windows,
the repo goes **inside WSL2**, not on `C:\`.

```bash
cp .env.example .env
# Generate secrets: POSTGRES_PASSWORD, AIRFLOW_JWT_SECRET, RELOAD_TOKEN
sed -i "s/^AIRFLOW_UID=.*/AIRFLOW_UID=$(id -u)/" .env

# MLflow :5000, Airflow :8080, API :8000
docker compose up -d --build

# Initial model (v1 -> @champion), then the API loads it
docker compose exec airflow-scheduler python -m bike.train
curl -X POST localhost:8000/reload \
  -H "X-Reload-Token: $(grep ^RELOAD_TOKEN= .env | cut -d= -f2-)"

# Simulated production: the DAG processes weeks 4..BIKE_LAST_WEEK
# (.env.example ships 12 for a quick test; 103 = Dec 2012, ~1 h)
docker compose exec airflow-scheduler airflow dags unpause bike_weekly_pipeline

# When it's done: did the DAG decide the same as the offline simulation?
docker compose exec airflow-scheduler python -m bike.audit
```

Other useful commands:

```bash
# Compare policies
docker compose exec airflow-scheduler python -m bike.offline --grid
docker compose exec airflow-scheduler \
  bash -c "cd /opt/airflow && python -m pytest -q"
```

## Layout

```
src/bike/      config, data, features, train, evaluate, registry,
               store (Postgres), simulate, monitor (Evidently), offline, pipeline, audit
api/           FastAPI app that serves @champion
airflow/dags/  weekly_pipeline.py (orchestrates bike.pipeline)
tests/         36 tests: sqlite + synthetic data, no external services
infra/         MLflow Dockerfile, Postgres init
requirements/  ml.lock (all images), Airflow constraints, dev.txt
```

## Next steps

- **Azure ML.** MLflow-compatible registry, a Managed Online Endpoint instead of the API, and Azure ML pipelines or Data Factory instead of Airflow.
- **Kubeflow Pipelines** as an alternative to Airflow on Kubernetes.
- Annual calendar and holiday features, or a longer training window.
- Multi-replica rollout: alias polling with a readiness gate instead of a `/reload` push.

## Questions this project answers

- **What if the actual value arrives 2 weeks late?** The error-based trigger is delayed by the same amount. The schedule still works, and drift (which didn't predict error here) would have to be validated as a proxy before relying on it.
- **Is the champion vs challenger comparison fair?** Both are evaluated on the same week W, which neither has seen. The challenger only uses [W−3, W−1].
- **How do you reproduce version N in 6 months?** Every run stores `git_sha`, `data_sha256`, the training window and the seed, and all images share `ml.lock`.

---

Dataset: Fanaee-T, Hadi (2013). *Bike Sharing*. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894 (CC BY 4.0)
