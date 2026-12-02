"""bike-demand weekly pipeline: simulated production, monitoring and champion/challenger retrain.

Each run (Saturday 00:00, 2011-2012) processes the week that just ended:

    simulate -> monitor -> decide -> branch -(yes)--> retrain.train_challenger
                                            |                   -> retrain.evaluate_and_promote
                                            \\-(no)--> skip_retrain

The logic lives in `bike.pipeline` (tested without Airflow) and is the same policy that
`bike.offline` selected. To run only a few weeks first: BIKE_LAST_WEEK=12 in .env.
"""

from __future__ import annotations

import os
from datetime import timedelta

from airflow.sdk import dag, get_current_context, task, task_group

from bike import config
from bike.pipeline import logical_date_for, week_for

LAST_WEEK = int(os.environ.get("BIKE_LAST_WEEK", "103"))  # 103 = last complete week


def _week() -> int:
    return week_for(get_current_context()["logical_date"])


@dag(
    dag_id="bike_weekly_pipeline",
    schedule="0 0 * * 6",  # Saturdays: 2011-01-01 was one, so every simulated week ends on one
    start_date=logical_date_for(config.FIRST_PRODUCTION_WEEK),  # 2011-02-05 -> week 4
    end_date=logical_date_for(LAST_WEEK),
    catchup=True,  # defaults to False in Airflow 3
    max_active_runs=1,
    default_args={
        "depends_on_past": True,  # week W+1 doesn't run if W failed
        "retries": 2,
        "retry_delay": timedelta(seconds=20),
    },
    tags=["mlops", "bike-demand"],
    doc_md=__doc__,
)
def bike_weekly_pipeline():
    @task
    def simulate() -> dict:
        from bike.simulate import simulate_week

        return simulate_week(_week())

    @task
    def monitor(sim: dict) -> dict:
        from bike.monitor import monitor_week

        r = monitor_week(_week())
        return {k: r[k] for k in ("week", "model_version", "mae", "wape", "drift_share")}

    @task
    def decide(mon: dict) -> dict:
        from bike.pipeline import decide as decide_fn

        return decide_fn(mon["week"], mon["wape"])

    @task.branch
    def branch(decision: dict) -> str:
        return "retrain.train_challenger" if decision["retrain"] else "skip_retrain"

    @task
    def skip_retrain() -> None:
        return None

    @task_group(group_id="retrain")
    def retrain(mon: dict, decision: dict):
        @task
        def train_challenger() -> dict:
            from bike.pipeline import train_challenger as train_fn

            return train_fn(_week())

        @task
        def evaluate_and_promote(challenger: dict, mon: dict, decision: dict) -> dict:
            from bike.pipeline import evaluate_and_promote as promote_fn

            return promote_fn(
                week=mon["week"],
                challenger=challenger,
                champion_mae=mon["mae"],
                champion_version=mon["model_version"],
                trigger=decision["trigger"],
            )

        evaluate_and_promote(train_challenger(), mon, decision)

    mon = monitor(simulate())
    decision = decide(mon)
    branch(decision) >> [retrain(mon, decision), skip_retrain()]


dag = bike_weekly_pipeline()
