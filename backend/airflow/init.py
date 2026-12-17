"""Idempotent metadata migration and local administrator creation."""
import json
import os
import subprocess

subprocess.run(["airflow", "db", "migrate"], check=True)
users = json.loads(subprocess.check_output(["airflow", "users", "list", "--output", "json"]))
username = os.environ.get("AIRFLOW_ADMIN_USER", "admin")
if not any(user["username"] == username for user in users):
    subprocess.run(["airflow", "users", "create", "--username", username,
        "--password", os.environ["AIRFLOW_ADMIN_PASSWORD"], "--firstname", "TrafficLens",
        "--lastname", "Admin", "--role", "Admin", "--email", "admin@trafficlens.local"], check=True)
