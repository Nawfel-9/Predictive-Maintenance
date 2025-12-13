# Predictive Maintenance System

This project implements a predictive maintenance system using the NASA Turbofan Engine Degradation Dataset (C-MAPSS).

## Project Structure

- `main.py`: Main execution script for training and evaluation.
- `dashboard.py`: Streamlit interactive dashboard for visualizing alerts.
- `data_loader.py`: Data loading utilities.
- `preprocessing.py`: Data preprocessing and feature engineering.
- `models.py`: Model definitions (Random Forest, XGBoost).
- `evaluation.py`: Evaluation metrics and reporting.
- `config.py`: Configuration settings.

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Main Pipeline

To train models and see evaluation metrics in the console:

```bash
python main.py
```

### 3. Run the Dashboard

To launch the interactive dashboard:

```bash
streamlit run dashboard.py
```
