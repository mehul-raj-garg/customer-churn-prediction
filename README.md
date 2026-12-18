# Customer Churn Prediction & Decision Intelligence System

An end-to-end machine learning project focused on predicting customer churn and extracting actionable insights from customer data.

The project uses the IBM Telco Customer Churn dataset to investigate customer behavior, develop classification models, evaluate their predictive performance, and establish a foundation for data-driven customer retention strategies.

The long-term objective is to evolve this project into a production-oriented decision intelligence system that connects machine learning predictions with business decisions.

---

## Project Objectives

- Perform exploratory data analysis to identify patterns associated with customer churn.
- Build a reproducible data cleaning and preprocessing workflow.
- Develop and compare multiple machine learning classification models.
- Evaluate models using metrics appropriate for an imbalanced classification problem.
- Interpret model behavior and identify important churn indicators.
- Translate predictive results into actionable customer retention insights.
- Progress toward a modular, deployable machine learning application.

## Dataset

**Dataset:** IBM Telco Customer Churn  
**Source:** Kaggle — Telco Customer Churn  
**File:** `WA_Fn-UseC_-Telco-Customer-Churn.csv`

The dataset contains information about 7,043 telecommunications customers, including:

- Customer demographics
- Account information
- Subscription and contract details
- Services used
- Billing information
- Customer churn status

| Dataset Property | Value |
|---|---:|
| Total records | 7,043 |
| Total columns | 21 |
| Target variable | `Churn` |
| Churned customers | 26.54% |
| Non-churned customers | 73.46% |

The `customerID` column is an identifier and is excluded from model training.

The target variable is `Churn`, containing two classes: `Yes` and `No`.

**Dataset setup:** Download the CSV file and place it inside:

`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

Raw dataset files are excluded from version control.

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   └── raw/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   └── 03_model_development.ipynb
│
├── src/
│   └── churn_prediction/
│       ├── __init__.py
│       │
│       ├── data/
│       │   ├── __init__.py
│       │   ├── cleaning.py
│       │   └── splitting.py
│       │
│       ├── features/
│       │   ├── __init__.py
│       │   └── preprocessing.py
│       │
│       └── models/
│
├── tests/
│
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Current Implementation

### 1. Exploratory Data Analysis

The initial analysis investigates:

- Dataset structure and feature distributions
- Missing values and data quality
- Churn distribution
- Numerical and categorical feature relationships
- Churn rates across contract types and services
- Correlations between numerical variables

Some notable observations:

- Month-to-month customers demonstrate substantially higher churn than customers on longer contracts.
- Customers with shorter tenure show higher churn.
- Electronic check users demonstrate a higher observed churn rate.
- Customers without technical support demonstrate higher observed churn.

These are observed associations in the dataset and should not be interpreted as proof of causation.

### 2. Data Cleaning and Preprocessing

The preprocessing workflow includes:

- Removing leading and trailing whitespace from categorical values.
- Converting `TotalCharges` into a numerical feature.
- Handling invalid or missing numerical values through imputation.
- Separating features and target variables.
- Excluding customer identifiers from model training.
- Performing stratified train-test splitting.

**Numerical features:**
- Median imputation
- Standard scaling

**Categorical features:**
- Most-frequent-value imputation
- One-hot encoding
- Handling previously unseen categories

A modular preprocessing architecture is implemented using Scikit-learn pipelines and `ColumnTransformer`.

Preprocessing is fitted on training data as part of the model pipeline to prevent information leakage from the test set.

### 3. Model Development

The following models have been implemented:

1. Dummy Classifier — baseline
2. Logistic Regression
3. Decision Tree
4. Random Forest
5. Gradient Boosting

The baseline establishes the performance of a classifier that always predicts the majority class.

The remaining models use integrated preprocessing and classification pipelines.

### 4. Initial Model Evaluation

The models were initially compared using:

- Accuracy
- Precision
- Recall
- F1-score

Initial results on the held-out test split:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8055 | 0.6572 | 0.5588 | 0.6040 |
| Gradient Boosting | 0.8062 | 0.6735 | 0.5241 | 0.5895 |
| Random Forest | 0.7779 | 0.6034 | 0.4759 | 0.5321 |
| Decision Tree | 0.7182 | 0.4703 | 0.4866 | 0.4783 |
| Dummy Classifier | 0.7346 | 0.0000 | 0.0000 | 0.0000 |

**Initial observation:** Logistic Regression achieved the highest F1-score among the implemented models, while Gradient Boosting achieved slightly higher accuracy and precision.

The Dummy Classifier demonstrates why accuracy alone is insufficient for this problem: predicting every customer as non-churning achieves approximately 73.46% accuracy but fails to identify churners.

These results are preliminary. Further cross-validation, threshold-independent evaluation, and final model selection are part of the ongoing evaluation phase. The held-out test results above are descriptive and should not be treated as an unbiased final estimate after model selection.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Development Environment | Jupyter Notebook |
| Version Control | Git, GitHub |

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/mehul-raj-garg/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Install the project in editable mode

```bash
pip install -e .
```

### 5. Add the dataset

Download the IBM Telco Customer Churn dataset and place the CSV file inside the `data/raw/` directory.

### 6. Run the notebooks

Execute the notebooks in the following order:

1. `01_data_exploration.ipynb`
2. `02_data_preprocessing.ipynb`
3. `03_model_development.ipynb`

---

## Development Roadmap

The project is being developed incrementally, with an emphasis on reproducibility, sound machine learning methodology, and production-oriented engineering.

### Phase 1 — Data Exploration
- [x] Dataset reconnaissance
- [x] Data quality analysis
- [x] Exploratory data analysis
- [x] Churn pattern investigation

### Phase 2 — Data Preprocessing
- [x] Modular data cleaning
- [x] Feature-target separation
- [x] Stratified train-test splitting
- [x] Numerical preprocessing pipeline
- [x] Categorical preprocessing pipeline
- [x] Integrated preprocessing architecture

### Phase 3 — Model Development
- [x] Dummy Classifier baseline
- [x] Logistic Regression
- [x] Decision Tree
- [x] Random Forest
- [x] Gradient Boosting
- [x] Initial model comparison

### Phase 4 — Model Evaluation and Selection
- [ ] ROC-AUC evaluation
- [ ] Precision-Recall analysis
- [ ] Confusion matrix analysis
- [ ] Stratified cross-validation
- [ ] Training and validation performance analysis
- [ ] Final model selection

### Phase 5 — Optimization and Interpretation
- [ ] Hyperparameter optimization
- [ ] Feature importance analysis
- [ ] Model interpretation
- [ ] Decision threshold analysis

### Phase 6 — Business Intelligence and Decision Analysis
- [ ] Customer risk segmentation
- [ ] Churn driver analysis
- [ ] Retention strategy recommendations
- [ ] Business impact analysis

### Phase 7 — Production Architecture
- [ ] Modular training and inference workflows
- [ ] Configuration management
- [ ] Model serialization
- [ ] Reproducible training pipeline

### Phase 8 — API Development
- [ ] FastAPI integration
- [ ] Pydantic request validation
- [ ] Prediction endpoints

### Phase 9 — Testing and Deployment
- [ ] Unit and integration testing
- [ ] Docker containerization
- [ ] CI/CD workflow
- [ ] Deployment and logging

### Phase 10 — Monitoring and Advanced Intelligence
- [ ] Data drift monitoring
- [ ] Model performance monitoring
- [ ] Retraining strategy
- [ ] SHAP-based explanations
- [ ] Experiment tracking
- [ ] Retention campaign simulation
- [ ] Decision optimization

---

## Project Direction

The intended outcome is not simply a model that predicts whether a customer will churn.

The broader goal is to develop a system that can:

1. Estimate customer churn risk.
2. Explain the factors contributing to individual predictions.
3. Segment customers according to their risk.
4. Support data-driven retention decisions.
5. Evaluate potential retention strategies.

The project will progressively incorporate machine learning engineering practices, software architecture, testing, deployment, and monitoring.

---

## Author

**Mehul Raj Garg**  
B.Tech — Computer Science and Engineering (AI & ML)

GitHub: [mehul-raj-garg](https://github.com/mehul-raj-garg)