# **Customer Churn Prediction System with Full MLOps Pipeline.**



## End-to-End Machine Learning System with Reproducible MLOps Architecture.

This project implements a production-grade machine learning system for predicting customer churn in a telecom service environment. The system integrates data engineering, machine learning modeling, experiment tracking, workflow orchestration, and deployment into a unified automated pipeline following modern MLOps practices.

Customer churn prediction is a critical task for telecom and subscription-based companies because acquiring new customers is significantly more expensive than retaining existing ones. By identifying customers who are likely to discontinue their service, companies can implement targeted retention strategies to improve customer loyalty and revenue stability.

This system uses multiple machine learning models to analyze customer behavior and predict churn probability. In addition to predictive analytics, the system includes an AI-powered retention incentive generator that produces personalized retention messages when churn risk is detected.

The entire system is designed to demonstrate real-world machine learning lifecycle management, combining several industry-standard MLOps technologies to ensure that the pipeline is reproducible, modular, automated, and production-ready.





# **Project Objectives**


The primary objective of this project is to design and implement a complete machine learning production pipeline that automates the process of training, evaluating, and deploying churn prediction models.

The system aims to achieve the following goals:

* Predict telecom customer churn using machine learning
* Track and compare multiple model experiments
* Automate the ML workflow using orchestration tools
* Enable reproducible pipelines through data versioning
* Deploy the best model using a REST API
* Generate AI-driven retention incentives
* Demonstrate real-world MLOps architecture



## **Data Preprocessing**

The preprocessing stage prepares the dataset for model training by performing several transformations:

* Handling missing values

* Converting data types

* Encoding categorical variables

* Scaling numerical features

* Splitting the dataset into training and testing sets

These preprocessing steps ensure that the data is suitable for machine learning algorithms.



## Key Technologies Used

This project integrates multiple modern MLOps tools and technologies.



| Technology     | Purpose                                 |
| ---------------| --------------------------------------- | 
| Python         | Core programming language               | 
| Scikit-learn   | Machine learning models                 | 
| Git            | Source code version control             | 
| DVC            | Data versioning and pipeline management | 
| MLflow         | Experiment tracking and model management| 
| Apache Airflow | Workflow orchestration                  | 
| DAHsHub        | Collaborative ML repository             | 
| FastAPI        | Real-time prediction API                | 
| Docker         | Containerized deployment                | 
| Pandas/ NumPy  | Data processing                         | 
| Matplotlib     | Model evaluation visualization          | 

These technologies together enable the implementation of a complete machine learning lifecycle system.



## System Architecture

The system architecture combines data engineering, machine learning, and deployment components into a single automated workflow.

Raw Dataset
     │
     ▼
Data Ingestion
     │
     ▼
Data Validation
     │
     ▼
Feature Engineering
     │
     ▼
Model Training
     │
     ▼
Model Evaluation
     │
     ▼
Best Model Selection
     │
     ▼
MLflow Experiment Tracking
     │
     ▼
Model Registration
     │
     ▼
FastAPI Prediction Service
     │
     ▼
Retention Incentive Generator


The architecture ensures that each stage of the machine learning lifecycle is automated, trackable, and reproducible.




## Machine Learning Pipeline Stages

The churn prediction pipeline consists of several modular stages.




### Data Ingestion

The first stage of the pipeline loads the telecom customer dataset into the system. The dataset contains customer attributes such as tenure, monthly charges, contract type, payment method, and internet service usage.

Data ingestion ensures that raw data is consistently loaded and validated before entering the machine learning pipeline.


Data Preprocessing

The preprocessing stage prepares the dataset for model training by performing several transformations:

Handling missing values
	•	Converting data types
	•	Encoding categorical variables
	•	Scaling numerical features
	•	Splitting the dataset into training and testing sets

These preprocessing steps ensure that the data is suitable for machine learning algorithms.



### Feature Engineering

Feature engineering extracts useful patterns from the raw dataset to improve model performance. In this stage, customer attributes are transformed into machine-readable numerical representations.

Examples include:
•	One-hot encoding categorical variables
	•	Normalizing numerical attributes
	•	Creating feature pipelines using Scikit-learn

This stage plays a crucial role in improving the predictive capability of the model.



### Model Training

Multiple machine learning models are trained using the processed dataset.

The models evaluated in this project include:
	•	Logistic Regression
	•	Random Forest
	•	Gradient Boosting / XGBoost

Each model is trained using the training dataset and evaluated using several performance metrics.



### Model Evaluation

The performance of the trained models is evaluated using multiple evaluation metrics.

Key evaluation metrics include:
	•	Accuracy
	•	Precision
	•	Recall
	•	F1 Score
	•	ROC-AUC
    

Visualizations such as confusion matrices and ROC curves are also generated to provide deeper insights into model performance.



### Model Selection

After evaluating all models, the best-performing model is selected based on ROC-AUC score, which is a reliable metric for binary classification problems like churn prediction.

The selected model is then saved and prepared for deployment.


## Experiment Tracking with MLflow

MLflow is used to track machine learning experiments throughout the training process.

Each experiment run logs the following information:
	•	Model parameters
	•	Training metrics
	•	Evaluation results
	•	Visual artifacts
	•	Serialized model files

MLflow allows researchers and engineers to compare multiple model runs and identify the most effective configuration.

The MLflow UI provides an interactive dashboard where experiment results can be analyzed and compared.


## Data Versioning with DVC

Data Version Control (DVC) is used to manage dataset versions and ensure reproducibility.

Unlike traditional Git repositories, large datasets and model artifacts are tracked using DVC instead of being stored directly in Git.

DVC enables:
	•	versioning of datasets
	•	reproducible ML pipelines
	•	storage of large files outside Git
	•	pipeline stage management

The pipeline stages are defined inside the dvc.yaml file.


## Workflow Automation with Apache Airflow

Apache Airflow orchestrates the entire machine learning workflow.

The Airflow DAG (Directed Acyclic Graph) defines the execution order of pipeline tasks.

Pipeline tasks include:
	•	Data ingestion
	•	Data validation
	•	Feature engineering
	•	Model training
	•	Model evaluation
	•	Model registration

Airflow ensures that the pipeline runs automatically and in the correct sequence.


## REST API Deployment with FastAPI

The trained churn prediction model is deployed using FastAPI, allowing predictions to be accessed via a REST API.

The API provides endpoints such as:

    Code:
        GET /health
        POST /predict


The /predict endpoint accepts customer attributes and returns the predicted churn probability along with the predicted churn label.

This enables integration with external applications such as dashboards or CRM systems.



## AI Retention Incentive Generator

To simulate intelligent business applications, the system includes a retention incentive generator.

If the model predicts that a customer is likely to churn, the system automatically generates a personalized retention message based on customer attributes.

Example output:

    Code: Dear customer, as a valued Fiber optic user with 24 months tenure, we are offering a loyalty discount and free streaming upgrade to enhance your experience.

This demonstrates how AI systems can support customer retention strategies in telecom businesses.



## Project Folder Structure

churn_mlops_project
│
├── api
│   └── main.py
│
├── src
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── retention_generator.py
│
├── dags
│   └── churn_pipeline_dag.py
│
├── data
│   ├── raw
│   └── processed
│
├── models
│   └── best_model.joblib
│
├── mlruns
│
├── dvc.yaml
├── dvc.lock
├── Dockerfile
├── docker-compose.yml
└── README.md



## Running the System

* Step 1 – Clone Repository
   
   Code:
        git clone <repository-url>
        cd churn_mlops_project

* Step 2 – Setup Virtual Environment
    
    Code:
        python -m venv .venv
        .venv\Scripts\activate

    Install dependencies
    
    Code:
        pip install -r requirements.txt

* Step 3 – Run DVC Pipeline
    
    Code:
        dvc repro

* Step 4 – Run MLflow
    
    Code:
        mlflow ui --backend-store-uri ./mlruns --port 5000
    Open:
        http://localhost:5000

* Step 5 – Start Airflow
    
    Code:
        docker compose up -d --build
    Open:
        http://localhost:8080

* Step 6 – Run API
   
    Code:
        uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
    Open:
        http://localhost:8000/docs




## Team Members

This project was developed collaboratively by a team of four members as part of a Machine Learning and MLOps academic project.

	

|        Name & Reg NO           |         Role                 | 
| ------------------------------ | ---------------------------- | 
| Chamindu Nimesh (22UG2-0052)   | ML Pipeline Development      | 
| Naduni Dilthuasha (22UG2-0118) | Data Engineering             | 
| Isuri Thilkananda (22UG2-0018) | MLOps Infrastructure         | 
| Aveesha Umali (22UG2-0032)     | MLOps Infrastructure         | 
| Nimasha Nawodya (22UG2-0172)   | API Development & Deployment | 



## Future Improvements

Several improvements can be implemented in future versions of this system:

    * Real-time data streaming integration
    * 
    * Automated hyperparameter optimization
    * 
    * Cloud deployment (AWS / Azure / GCP)
    * 
    * Model drift detection and monitoring
    * 
    * Real-time customer dashboard
    * 
    * Integration with CRM systems

# License

This project is developed for academic purposes as part of a Machine Learning module.
