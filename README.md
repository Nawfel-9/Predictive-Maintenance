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

**The scores in the PDF report (F1 of 0.96 for XGBoost and 0.92 for Random Forest) should not be relied on.** They came from an earlier version that split the data by row, so cycles of the same engine were in both the training and the test set. The corrected scores are below.

### Results (FD001)

The task is to predict whether an engine will fail within 30 cycles.

| Evaluated on | Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Official test set, all cycles | Random Forest | 0.704 | 0.759 | 0.730 | 0.993 |
| | XGBoost | 0.786 | 0.720 | 0.752 | 0.995 |
| Official test set, last cycle of each engine | Random Forest | 0.957 | 0.880 | 0.917 | 0.988 |
| | XGBoost | 0.955 | 0.840 | 0.894 | 0.991 |
| Validation engines (20 of the 100 training engines) | Random Forest | 0.814 | 0.932 | 0.869 | 0.992 |
| | XGBoost | 0.853 | 0.892 | 0.872 | 0.992 |

- **All cycles** is the harder test: only 332 of its 13,096 rows (2.5%) are within 30 cycles of failure, against about 15% in the training data. Accuracy is about 0.99 there, but always answering "no failure" would already score 0.975.
- **Last cycle** covers only 100 engines, 25 of them close to failure, so one engine changes recall by 0.04.
- The two models perform about the same. Changing the random seed moves F1 by up to 0.03 on all cycles and 0.07 on the last cycle.

Measured with scikit-learn 1.9.1, XGBoost 3.1.2 and pandas 3.1.2. Other versions can give slightly different numbers.

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download the Data

Download [CMAPSSData.zip](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) from NASA and put `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in a `data/` folder.

### 3. Run the Main Pipeline

To train models and see evaluation metrics in the console:

```bash
python main.py
```

### 4. Run the Dashboard

To launch the interactive dashboard:

```bash
streamlit run dashboard.py
```
