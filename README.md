# 📱 Mobile Addiction Prediction — End-to-End MLOps Platform

An end-to-end Machine Learning Operations (MLOps) project that predicts smartphone addiction levels from mobile usage and behavioral indicators. The repository brings together data ingestion, validation, preprocessing, feature engineering, model training, evaluation, experiment tracking, an interactive Streamlit application, and statistical data-drift monitoring.

The prediction target is `addiction_level`, with scores represented on a scale from **1 to 10**.

> **Disclaimer:** This project is intended for educational and informational purposes. Its predictions are not a medical diagnosis and should not be used as a substitute for professional assessment.

---

## 🚀 Key Project Highlights

- **End-to-end ML workflow:** data ingestion, validation, preprocessing, training, and evaluation.
- **Reproducible pipeline:** DVC stages and centralized configuration through `params.yaml`.
- **Experiment tracking:** MLflow logs model parameters, metrics, and artifacts.
- **Model comparison:** evaluates Linear Regression, Decision Tree, Random Forest, and Gradient Boosting candidates.
- **Champion selection:** applies a generalization-gap constraint and cost-aware selection criteria.
- **Behavioral feature engineering:** derives usage intensity, activity allocation, and sleep-related features.
- **Interactive application:** Streamlit interface for prediction and model/monitoring views.
- **Data-drift monitoring:** uses the two-sample Kolmogorov–Smirnov (KS) test to compare production inference data with reference data.
- **Automated tests and container support:** pytest configuration, Dockerfile, and Docker Compose.

---

## 📊 Model Performance

The committed `reports/metrics.json` contains the following evaluation results:

| Metric | Recorded value |
| :--- | ---: |
| **R² Score** | `0.9409` |
| **Mean Absolute Error (MAE)** | `0.2569` |
| **Root Mean Squared Error (RMSE)** | `0.3967` |
| **Mean Squared Error (MSE)** | `0.1574` |

These are the values in the repository's current metrics artifact. Results may change when the pipeline is rerun with different data or configuration.

### 🏆 Model Selection Leaderboard

The committed `reports/model_selection.json` and `reports/model_comparison.csv` identify **Gradient Boosting** as the selected champion.

| Model candidate | Validation R² | Training R² | R² gap | Model size | Training time | Prediction time | Selection status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Gradient Boosting** | **99.05%** | **99.98%** | **0.93 pp** | **2.79 MB** | **11.21 s** | **88.98 ms** | 🏆 **CHAMPION** |
| Random Forest | 96.89% | 98.89% | 2.00 pp | 13.12 MB | 3.13 s | 3482.37 ms | Eligible |
| Linear Regression | 78.39% | 78.80% | 0.41 pp | 0.002 MB | 0.03 s | 86.95 ms | Eligible |
| Decision Tree | 88.66% | 94.98% | 6.31 pp | 0.06 MB | 0.01 s | 77.39 ms | Disqualified by gap |

*Leaderboard values are the recorded model-selection results, not the test metrics shown above. Prediction latency is the value recorded in the model-selection report.*

### Champion selection policy

The model-selection report records the following governance rules:

1. **Generalization-gap filter:** candidates must have an R² training-validation gap below `5.0` percentage points.
2. **Performance tolerance:** eligible candidates within `1.0` percentage point of the highest validation R² are considered for cost-weighted selection.
3. **Cost-aware comparison:** model size, training time, and prediction latency are weighted at `0.40`, `0.30`, and `0.30`, respectively.

---

## 🏗️ MLOps Workflow

```text
Raw Dataset
    │
    ▼
Stage 1 — Data Ingestion
src/data_ingestion.py
    │
    ▼
Stage 2 — Data Validation
src/data_validation.py
    │
    ▼
Stage 3 — Data Preprocessing
src/data_preprocessing.py
    │
    ▼
Feature Engineering
src/feature_engineering.py
    │
    ▼
Stage 4 — Model Training
src/model_training.py
    │
    ├── MLflow experiment tracking
    │
    ▼
Stage 5 — Model Evaluation
src/model_evaluation.py
    │
    ├── Metrics and prediction outputs
    └── Evaluation plots
    │
    ▼
Streamlit Application
app/app.py
    │
    ├── Prediction interface
    └── Production inference logging
    │
    ▼
Data Drift Monitoring
src/monitor_drift.py
    │
    └── KS statistical tests and drift reports
```

The DVC pipeline is defined in `dvc.yaml`. Feature engineering and drift monitoring are implemented as separate source modules in the repository.

---

## 🧠 Behavioral Feature Engineering

The feature-engineering module (`src/feature_engineering.py`) creates behavioral ratios and interaction features from mobile usage indicators. It selects 15 features for its engineered train/test outputs.

| Engineered feature | Formulation | Purpose |
| :--- | :--- | :--- |
| `weekend_minus_daily` | `weekend_usage_hours - daily_usage_hours` | Compares weekend usage with daily usage |
| `usage_per_check` | `daily_usage_hours / (phone_checks_per_day + 1.0)` | Measures usage duration relative to checking frequency |
| `checks_per_hour` | `phone_checks_per_day / (daily_usage_hours + 0.1)` | Measures phone-checking frequency relative to usage |
| `social_gaming_total` | `time_on_social_media + time_on_gaming` | Combines social-media and gaming time |
| `leisure_share` | `social_gaming_total / (daily_usage_hours + 0.1)` | Estimates the leisure share of daily usage |
| `apps_x_usage` | `apps_used_daily * daily_usage_hours` | Captures the interaction between app variety and usage |
| `usage_sleep_ratio` | `daily_usage_hours / (sleep_hours + 0.1)` | Relates daily phone usage to sleep duration |
| `bedtime_share` | `screen_time_before_bed / (daily_usage_hours + 0.1)` | Estimates the share of usage before bedtime |

The module also computes additional diagnostic features, including `productive_share`, `sleep_deficit`, `wellbeing_score`, and `usage_sq` when their required input columns are available.

### Selected feature set

The 15 selected features are:

- `daily_usage_hours`
- `sleep_hours`
- `exercise_hours`
- `phone_checks_per_day`
- `apps_used_daily`
- `time_on_social_media`
- `time_on_gaming`
- `weekend_minus_daily`
- `usage_per_check`
- `checks_per_hour`
- `social_gaming_total`
- `leisure_share`
- `apps_x_usage`
- `usage_sleep_ratio`
- `bedtime_share`

---

## 🔬 Data Drift Monitoring

The monitoring module (`src/monitor_drift.py`) compares production inference records against the reference training features using the **two-sample Kolmogorov–Smirnov (KS) test**.

- **Reference data:** `data/processed/X_train.csv`
- **Inference log:** `data/monitoring/production_inferences.csv`
- **Feature-level drift condition:** a feature is flagged when its KS-test `p-value` is below `0.05`.
- **Reports:** the module generates structured and human-readable drift reports.

Run the drift-monitoring module from the repository root:

```bash
python -m src.monitor_drift
```

The report outputs are written under `reports/`:

- `drift_report.json`
- `drift_report.html`
- `drift_alert.md`

The monitoring module also supports optional webhook notifications when configured.

---

## 🖥️ Streamlit Application

The Streamlit application is located at `app/app.py`.

Run it locally:

```bash
streamlit run app/app.py
```

The application provides an interface for exploring mobile-use addiction predictions and the project's model/monitoring functionality. The exact screens and available controls are defined in the application source.

---

## 🧰 Technology Stack

| Area | Tools |
| :--- | :--- |
| Programming language | Python |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Statistical monitoring | SciPy |
| Experiment tracking | MLflow |
| Pipeline orchestration | DVC |
| Web application | Streamlit |
| Visualization | Matplotlib, Seaborn |
| Model/artifact persistence | joblib |
| Testing | pytest |
| Containerization | Docker, Docker Compose |

---

## 📂 Repository Structure

```text
Mobile-Addiction-Prediction-MLOps/
├── .streamlit/
│   └── config.toml
├── app/
│   └── app.py
├── data/
│   ├── raw/
│   │   └── phone_addiction_dataset.csv
│   ├── processed/
│   └── monitoring/
│       └── production_inferences.csv
├── models/
│   ├── model.pkl
│   ├── model.joblib
│   └── preprocessor.joblib
├── notebooks/
│   └── eda.ipynb
├── reports/
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── model_selection.json
│   ├── predictions.csv
│   └── plots/
├── src/
│   ├── utils/
│   ├── data_ingestion.py
│   ├── data_validation.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
├── tests/
├── config.py
├── params.yaml
├── dvc.yaml
├── dvc.lock
├── pytest.ini
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

---

## ⚡ Quick Start Guide

### 1. Clone the repository

```bash
git clone https://github.com/amar9100/Mobile-Addiction-Prediction-MLOps.git
cd Mobile-Addiction-Prediction-MLOps
```

### 2. Create and activate a virtual environment

**Windows PowerShell**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the Streamlit application

```bash
streamlit run app/app.py
```

Open the local URL printed in the terminal (typically `http://localhost:8501`).

---

## 🔁 Reproduce the DVC Pipeline

Run the complete pipeline from the project root:

```bash
dvc repro
```

Inspect the pipeline graph:

```bash
dvc dag
```

View tracked metrics:

```bash
dvc metrics show
```

Pipeline parameters and paths are configured in `params.yaml`.

To run the feature-engineering module separately:

```bash
python src/feature_engineering.py
```

---

## 🧪 Run Tests

Run the repository's test suite from the project root:

```bash
pytest
```

For verbose test output:

```bash
pytest -v
```

---

## 🐳 Docker Deployment

Build the Docker image:

```bash
docker build -t mobile-addiction-prediction .
```

Run the container:

```bash
docker run --rm -p 8501:8501 mobile-addiction-prediction
```

Or use Docker Compose:

```bash
docker compose up --build
```

Open `http://localhost:8501` in your browser.

Stop Docker Compose:

```bash
docker compose down
```

---

## ⚙️ Configuration

The `params.yaml` file centralizes pipeline configuration, including:

- Target column and project settings.
- Input and output data paths.
- Preprocessing and train/test split settings.
- Model algorithm and hyperparameters.
- Evaluation output paths.
- MLflow tracking URI and experiment name.

Update configuration values there before running the DVC pipeline.

---

## 🤝 Contributing

Contributions, issues, and suggestions are welcome.

1. Fork the repository.
2. Create a feature branch: `git checkout -b feature/your-feature`.
3. Make your changes and add or update tests.
4. Run the test suite: `pytest`.
5. Commit your changes and open a pull request.

---

## 📄 License

No license file was identified in the repository at the time this README was prepared. Unless a license is added, the project is not explicitly released under an open-source license.

---

## 👨‍💻 Author

**amar9100**

- GitHub: [@amar9100](https://github.com/amar9100)
- Project repository: [Mobile-Addiction-Prediction-MLOps](https://github.com/amar9100/Mobile-Addiction-Prediction-MLOps)
