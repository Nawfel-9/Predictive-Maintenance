# Predictive Maintenance

Predicts whether a turbofan engine will fail within the next 30 flights, from its sensors. Trained on the NASA C-MAPSS dataset.

**[Read the project report](https://nawfel-9.github.io/Predictive-Maintenance/)** · [Lire le rapport en français](https://nawfel-9.github.io/Predictive-Maintenance/fr/)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/preview-dark.png">
  <img src="docs/preview-light.png" alt="Sensors of an engine drifting at the end of its life, and the failure probability rising before the failure">
</picture>

Sensors of one engine over its life (a), and the prediction for an engine the model had never seen (b).

## Results

| Evaluated on | Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Official test, last cycle of each engine | Random forest | 0.957 | 0.880 | **0.917** | 0.988 |
| | XGBoost | 0.955 | 0.840 | 0.894 | 0.991 |
| Official test, all cycles | Random forest | 0.704 | 0.759 | 0.730 | 0.993 |
| | XGBoost | 0.786 | 0.720 | **0.752** | 0.995 |

All 20 validation engines are announced before they fail, 29 cycles ahead for the median engine. The two models are equivalent: changing the random seed moves the scores more than changing the model.

> The first report of this project, a PDF now removed, gave an F1 of 0.96. It was measured on engines also present in the training data and should not be used. The [method chapter](https://nawfel-9.github.io/Predictive-Maintenance/report/method/) explains the mistake.

## Quick start

```bash
git clone https://github.com/Nawfel-9/Predictive-Maintenance
cd Predictive-Maintenance
pip install -r requirements.txt
python main.py                 # train and evaluate
streamlit run dashboard.py     # interactive dashboard
```

The first run downloads the data from NASA. If that fails, download [CMAPSSData.zip](https://data.nasa.gov/docs/legacy/CMAPSSData.zip) and place `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` in `data/`.

## Structure

| Path | Content |
|---|---|
| `preprocessing.py` | labels, features, split by engine |
| `models.py`, `evaluation.py` | random forest, XGBoost and their scores |
| `main.py`, `dashboard.py` | the complete run, and the Streamlit interface |
| `tests/` | checks that no engine is in two sets |
| `docs/` | source of the report; `docs/evaluation/evaluate.py` repeats the measurements |

## Documentation

- **[Project report](https://nawfel-9.github.io/Predictive-Maintenance/)**, in English and [French](https://nawfel-9.github.io/Predictive-Maintenance/fr/): method, figures, measured results and limits.

## Authors

Fatima Ezzahrae Akebli, [Naoufal El Khamkhoumi](https://github.com/Nawfel-9), Hachim Bouabdillah, Abdellah Baqua, Halima Elfilali Ech-Chafiq.
