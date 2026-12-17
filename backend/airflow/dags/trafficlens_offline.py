"""High-level orchestration only: no video decoding, frames or tracking in Airflow."""
from datetime import datetime, timedelta, timezone
import json
import os
from urllib.request import Request, urlopen

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.sensors.python import PythonSensor

API = os.environ.get("TL_API_URL", "http://api:8000/api")


def call(stage, body):
    req = Request(f"{API}/orchestration/{stage}", data=json.dumps(body).encode(),
                  headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(req, timeout=180) as response:
        return json.load(response)


def dataset():
    return call("dataset", {})["run_ids"]


def dependencies():
    with urlopen(f"{API}/pipeline/health", timeout=30) as response:
        return json.load(response)["ready"]


def stage(name, ti):
    return call(name, {"run_ids": ti.xcom_pull(task_ids="check_dataset")})["ready"]


def verify(ti):
    if not stage("verify", ti):
        raise RuntimeError("Verification incomplete; DAG must not report success")


with DAG(
    "trafficlens_offline", start_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    schedule="* * * * *", catchup=False, max_active_runs=1,
    is_paused_upon_creation=False, dagrun_timeout=timedelta(hours=24),
    default_args={"retries": 3, "retry_delay": timedelta(seconds=30),
                  "retry_exponential_backoff": True, "execution_timeout": timedelta(hours=12)},
    tags=["trafficlens", "offline"],
) as dag:
    check = PythonOperator(task_id="check_dataset", python_callable=dataset)
    health = PythonSensor(task_id="wait_dependencies", python_callable=dependencies,
                          mode="reschedule", poke_interval=30, timeout=43200)
    analyze = PythonSensor(task_id="analyze_ai", python_callable=stage, op_kwargs={"name": "analyze"},
                           mode="reschedule", poke_interval=15, timeout=43200)
    index = PythonSensor(task_id="index_results", python_callable=stage, op_kwargs={"name": "index"},
                         mode="reschedule", poke_interval=15, timeout=3600)
    verified = PythonOperator(task_id="verify_results", python_callable=verify)
    check >> health >> analyze >> index >> verified
