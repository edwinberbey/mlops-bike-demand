# Maintenance log: December 2, 2026

Follow-up work after the `v1.0` release and the English translation (PR #2): a review of `bike.pipeline`, a cleanup of Spanish metadata left in the MLflow store, and screenshots of the running stack.

- **Code:** PR #3, squash-merged as `c9cd918`
- **Data:** MLflow model version tags (not tracked in git)
- **Results unchanged:** the 2012 numbers, the policy and the 100/100 audit are not affected

---

## 1. `reload_api` / `decide` review (PR #3)

A review of `src/bike/pipeline.py` found four points, none of which changed the reported results.

| # | Problem | Fix |
|---|---|---|
| 1 | `time.sleep(2**i)` also ran after the last failed attempt, adding 4 s before raising | Sleeps only *between* attempts (1 s, 2 s). The waits between retries are unchanged. |
| 2 | `_api()` created an `httpx.Client` that was never closed | A client created inside `reload_api` is closed when it returns; a client passed in still belongs to the caller. `_api()` was removed. |
| 3 | `X-Reload-Token: ""` was sent when `RELOAD_TOKEN` was unset | The header is only sent when the token is set, which matches the API, where the token is optional. A 401 raises `ReloadUnauthorizedError` at once with a clear message ("is not set" / "does not match the API's") instead of being retried 3 times and rolled back with a generic error. |
| 4 | The 5-week schedule counts from the last retrain *attempt*, so a rejected challenger also restarts the clock | **Behavior kept, now documented** in the `decide()` docstring and in both READMEs. Counting from the last promotion would retrain every week after a rejection until a challenger wins. It's also the rule `bike.offline` selected the policy with, so changing it would break the audit. |

Point 3 deliberately does not make the pipeline fail at startup when the token is missing: `api/main.py` only requires `X-Reload-Token` if `RELOAD_TOKEN` is set, and the tests run without it.

### Tests

New, in `tests/test_pipeline.py` (no MLflow; the API is an `httpx.MockTransport`):

- `test_reload_sleeps_only_between_attempts`
- `test_reload_401_fails_fast`
- `test_reload_sends_token_only_when_set`
- `test_reload_closes_only_the_client_it_creates`

`test_rollback_also_reloads_api_when_health_fails`: its fake response now has `status_code = 200`. Without it, the new 401 check raised an `AttributeError`, and the test would have kept passing for the wrong reason.

**CI:** 39 passed + 1 skipped in *Lint + tests*. The skipped one, `test_dag_structure`, passes in *Images + DAG on Airflow 3.3.1*. **40 tests in total** (36 before).

---

## 2. MLflow tags translated to English (data, not in git)

PR #2 translated the code, but tags already written to the MLflow store kept the Spanish text of the original runs. A scan of the whole store (registered model, 29 versions, 4 experiments, 130 runs: tags, params, run and metric names) found Spanish in one place only: the `promotion_reason` tag on **24 model versions**.

| Before | After (format written by the current code) |
|---|---|
| `semana 98: MAE 71.79 < 84.83 del champion v27 (margen 5%, disparo por error)` | `week 98: MAE 71.79 < 84.83 of champion v27 (margin 5%, triggered by error)` |
| `… disparo por calendario)` | `… triggered by schedule)`, the same mapping `bike.audit` applies to old Postgres rows |
| `bootstrap: primer modelo registrado` (v1) | `bootstrap: first registered model` |
| `mismo modelo que v1, re-registrado con baseline_holdout_mae y oob_mae` (v3, written by hand) | `same model as v1, re-registered with baseline_holdout_mae and oob_mae` |

**How it was done:**
1. **Dry run:** each value was matched against the known Spanish formats from git history (`3fd5532`), and the result was printed without writing anything.
2. **Count check:** the first dry run matched 23 values against 24 found by the scan. The difference was v3's hand-written note, which was then added to the mapping.
3. **Apply:** the script refuses to write if any value doesn't match a known pattern. Only `promotion_reason` was changed.
4. **Verification:** a second scan found no Spanish left. `@champion` is still v28, and `promoted_at` and `challenger_for_week` are unchanged.

**Why it's safe:** no code reads `promotion_reason` (it's only written, in `bike.registry.set_champion`), so the audit and the pipeline are unaffected.

**Backup:** the Spanish originals are in `reports/promotion_reason_backup_es.json` on the machine that ran the stack. `reports/` is git-ignored, so the file is local only.

---

## 3. Screenshots of the running stack

The "screenshots worth having" are now taken. They're shown on the project page at https://edwinberbey.dev/projects/mlops-bike-demand:

- **Airflow 3:** `bike_weekly_pipeline` grid with the last 50 of the 100 weekly runs. The `retrain` group runs only in weeks where a trigger fired; `skip_retrain` runs in the rest.
- **MLflow:** the `bike-demand` registry. v28 holds `@champion`; v29, the challenger for week 103 (Dec 22–28, 2012), was rejected by the gate.
- **FastAPI:** a live `GET /model-info` from `/docs`, serving v28.

To retake them:
- **Airflow grid:** Options → *Number of Dag Runs* = 50 (the UI maximum, so all 100 runs can't be shown at once), *Expand all task groups*, *Collapse Details Panel*.
- **MLflow:** close the *MLflow Assistant* panel first.
- **Swagger:** `GET /model-info` → *Try it out* → *Execute* (read-only).

One thing the `/model-info` screenshot shows: v28's holdout MAE (71.8) is slightly worse than the hour-and-workday baseline (70.6). Its holdout is week 98 (Nov 17–23, 2012, Thanksgiving week). This fits the *Holidays* limitation in the README: a 3-week window can't learn annual seasonality.

---

## 4. Operational notes

- **Only the API image contains the code** (`COPY src` in `api/Dockerfile`). Airflow mounts `./src` and always runs the current code; MLflow doesn't include it. After changing `src`, run `docker compose build` before `up`.
- **`docker compose down` keeps the data. `docker compose down -v` deletes it**: the `postgres-data` (MLflow and Airflow backends, prediction and decision log), `mlflow-artifacts` and `airflow-logs` volumes.
- **Squash merges:** git doesn't see a squash-merged branch as merged, so deleting it locally needs `git branch -D`. Check that the PR is merged first.
