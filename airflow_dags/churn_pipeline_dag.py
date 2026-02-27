from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
import subprocess

PROJECT_DIR = "/opt/project"

def run_step(step: str):
    cmd = f"cd {PROJECT_DIR} && python {step}"
    subprocess.run(cmd, shell=True, check=True)

with DAG(
    dag_id="churn_mlops_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    tags=["churn", "mlops"],
) as dag:

    data_ingestion = PythonOperator(
        task_id="data_ingestion",
        python_callable=run_step,
        op_args=["src/data_ingestion.py"],
    )

    data_validation = PythonOperator(
        task_id="data_validation",
        python_callable=run_step,
        op_args=["src/preprocessing.py"],
    )

    feature_engineering = PythonOperator(
        task_id="feature_engineering",
        python_callable=run_step,
        op_args=["src/preprocessing.py"],
    )

    model_training = PythonOperator(
        task_id="model_training",
        python_callable=run_step,
        op_args=["src/train.py"],
    )

    model_evaluation = PythonOperator(
        task_id="model_evaluation",
        python_callable=run_step,
        op_args=["src/evaluate.py"],
    )

    model_registration = PythonOperator(
        task_id="model_registration",
        python_callable=run_step,
        op_args=["src/evaluate.py"],
    )

    data_ingestion >> data_validation >> feature_engineering >> model_training >> model_evaluation >> model_registration