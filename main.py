"""Trains the two models and measures them. The tables are saved in results/.

    python main.py
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

import config
import data_loader
import models
from preprocessing import feature_columns, prepare_datasets


def main():
    results = Path(config.RESULTS_FOLDER)
    results.mkdir(exist_ok=True)

    train, validation, test = prepare_datasets(*data_loader.load_data())
    for name, data in (("Training", train), ("Validation", validation), ("Official test", test)):
        print(f"{name}: {len(data):,} cycles from {data['unit_number'].nunique()} engines, "
              f"{data[models.TARGET].mean():.1%} close to a failure")
    print(f"Features: {len(feature_columns(train))}")

    trained = {}
    for name in models.MODELS:
        print(f"\nTraining: {name}")
        trained[name] = models.train(name, train)
        folds = models.cross_validate(trained[name], train)
        print(f"F1 on 5 groups of engines: {folds.mean():.3f} (from {folds.min():.3f} to {folds.max():.3f})")

    last_cycles = test.groupby("unit_number").tail(1)
    tables = {}
    for title, data, file in (
        ("Validation engines", validation, "validation_metrics.csv"),
        ("Official test, all cycles", test, "model_metrics.csv"),
        ("Official test, last cycle of each engine", last_cycles, "test_last_cycle_metrics.csv"),
    ):
        table = pd.DataFrame({
            name: models.score(data[models.TARGET], models.failure_probability(model, data))
            for name, model in trained.items()
        }).T.rename_axis("Model")
        table.to_csv(results / file)
        tables[title] = table
        print(f"\n{title}\n{table.round(3).to_string()}")

    # The test set must not be used to choose, otherwise its score would be too good.
    print(f"\nBest model on the validation engines: {tables['Validation engines']['F1-Score'].idxmax()}")

    for name, model in trained.items():
        predicted = models.failure_probability(model, test) >= 0.5
        (right_rest, false_alarms), (missed, right_alarms) = confusion_matrix(test[models.TARGET], predicted)
        print(f"\n{name}, official test, all cycles: {right_alarms} right alarms, {false_alarms} false alarms, "
              f"{missed} missed, {right_rest} rightly quiet")
        importance = pd.Series(model.feature_importances_, feature_columns(train), name="importance")
        importance = importance.sort_values(ascending=False).rename_axis("feature")
        importance.to_csv(results / f"{name.lower().replace(' ', '_')}_feature_importance.csv")
        print(f"Most useful features: {', '.join(importance.index[:5])}")


if __name__ == "__main__":
    main()
