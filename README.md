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

## Evaluation

- Training and validation sets contain different engines. Cross-validation is also grouped by engine.
- The scaler is fitted on the training engines only.
- Final metrics come from the official C-MAPSS test set (`test_FD001.txt` with `RUL_FD001.txt`), on all cycles and on the last cycle of each engine.

**The scores in the PDF report (F1 of 0.96 for XGBoost and 0.92 for Random Forest) should not be relied on.** They came from an earlier version that split the data by row, so cycles of the same engine were in both the training and the test set. Run `main.py` to get the corrected scores.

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
