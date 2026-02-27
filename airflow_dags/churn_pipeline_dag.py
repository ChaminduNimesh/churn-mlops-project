from datetime import datetime
from airflow import DAG
from airflow.operators.python import PythonOperator
import subprocess

def run_cmd(cmd: str):
    result = subprocess.run(cmd, shell=True, check=True, capture_output=True, text=True)
    print(result.stdout)

with DAG(
    dag_id="churn_mlops_pipeline",
    start_date=datetime(2026, 1, 1),
    schedule_interval=None,
    catchup=False,
    tags=["churn", "mlops"]
) as dag:

    ingestion = PythonOperator(
        task_id="data_ingestion",
        python_callable=run_cmd,
        op_args=["python src/data_ingestion.py"]
    )

    validation = PythonOperator(
        task_id="data_validation",
        python_callable=run_cmd,
        op_args=["python src/preprocessing.py"]
    )

    feature_engineering = PythonOperator(
        task_id="feature_engineering",
        python_callable=run_cmd,
        op_args=["echo Feature engineering is inside preprocessing"]
    )

    training = PythonOperator(
        task_id="model_training",
        python_callable=run_cmd,
        op_args=["python src/train.py"]
    )

    evaluation = PythonOperator(
        task_id="model_evaluation",
        python_callable=run_cmd,
        op_args=["python src/evaluate.py"]
    )

    registration = PythonOperator(
        task_id="model_registration",
        python_callable=run_cmd,
        op_args=["echo Model saved at models/best_model.joblib"]
    )

    ingestion >> validation >> feature_engineering >> training >> evaluation >> registration