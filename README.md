# InsightFlow Backend ML Pipeline

## Project Overview

This project simulates an AI backend internship workflow focused on structured data processing, classification, debugging, and automated testing.

## What a reviewer should understand first

InsightFlow is a backend ML workflow that takes raw operational data, prepares it, trains a classifier, evaluates the result, and checks the pipeline with tests. It is meant to show the engineering around ML, not only a notebook experiment.

- **Who uses it:** a backend ML engineer, data engineer, or internship reviewer looking for reproducible ML code.
- **Problem it solves:** ML demos often fail because data cleaning, debugging checks, model artifacts, and evaluation outputs are not organized as a repeatable pipeline.
- **What to try:** run the prepare, train, evaluate, and test commands in order. Then inspect `models/`, `data/processed/`, and `results/`.
- **What makes it SWE-level:** separate pipeline modules, command-line interfaces, validation/debug utilities, generated artifacts, and coverage reporting.

It includes:

- A structured data preprocessing pipeline for backend-ready ML inputs
- A classification workflow using Scikit-learn
- Data quality and debugging utilities to catch invalid values and pipeline issues early
- Automated tests with coverage reporting to improve reliability
- Notebook and reporting outputs for quick demos

The goal is to present a project that reflects backend ML engineering work in a clean, reproducible format.

---

## Repository Structure

```text
InsightFlow/
├── data/
│   ├── raw/                         # Raw CSV input
│   ├── processed/                   # Cleaned datasets created by scripts
│   └── README.md
├── models/                          # Saved model artifacts
├── notebooks/
│   ├── BackendPipelineWalkthrough.ipynb
│   └── README.md
├── results/                         # Metrics, reports, and coverage output
├── src/
│   ├── prepare_data.py              # Data cleaning and feature generation
│   ├── debug_checks.py              # Pipeline debugging and validation checks
│   ├── train.py                     # Classification training script
│   ├── evaluate.py                  # Model evaluation and plots
│   └── utils.py                     # Shared helpers
├── tests/
│   └── test_pipeline.py             # Pytest coverage for data and model pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Run the Project

```bash
python src/prepare_data.py --raw_dir data/raw --processed_dir data/processed
python src/train.py --processed_dir data/processed --models_dir models
python src/evaluate.py --processed_dir data/processed --models_dir models --results_dir results
pytest tests --cov=src --cov-report=term-missing --cov-report=json:results/coverage.json
```

---

## Open the Frontend

Open `web/index.html` in your browser for a non-technical walkthrough of the pipeline. It shows the purpose of each step, the artifacts a reviewer should inspect, and why the backend ML workflow is more than a notebook demo.

---

## Outputs

After running the project, you should have:

- Processed features in `data/processed/`
- Trained model artifacts in `models/`
- Evaluation reports in `results/`
- Coverage results in `results/coverage.json`

---
