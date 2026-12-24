"""Measure the models and write the values used by the documentation figures.

    python docs/evaluation/evaluate.py

Run from the project root, with the NASA files in data/ (see the README).
Prints the tables of the results chapter and writes docs/src/data/results.json.
"""

import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import config
import data_loader
import models
import preprocessing

TARGET = "failure_imminent"
TRAINERS = {"Random Forest": models.train_random_forest, "XGBoost": models.train_xgboost}


def quiet(function, *args):
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args)


def scores(y, probability):
    predicted = probability >= 0.5
    return {
        "precision": round(precision_score(y, predicted), 3), "recall": round(recall_score(y, predicted), 3),
        "f1": round(f1_score(y, predicted), 3), "auc": round(roc_auc_score(y, probability), 3),
    }


def main():
    raw_train, raw_test, rul = quiet(data_loader.load_data)
    train, val, test, features = quiet(preprocessing.prepare_datasets, raw_train, raw_test, rul)
    last = ~test["unit_number"].duplicated(keep="last")
    results = {"scores": {}, "leak": {}, "threshold": {}, "importance": {}}
    probability = {}
    for name, trainer in TRAINERS.items():
        model = quiet(trainer, train[features], train[TARGET], train["unit_number"])
        p = {k: model.predict_proba(part[features])[:, 1] for k, part in (("val", val), ("test", test))}
        probability[name] = p
        results["scores"][name] = {
            "validation": scores(val[TARGET], p["val"]), "all": scores(test[TARGET], p["test"]),
            "last": scores(test[TARGET][last], p["test"][last.to_numpy()]),
        }
        # Importance added up per sensor, whatever the derived feature
        total = {}
        for feature, value in zip(features, model.feature_importances_):
            sensor = "_".join(feature.split("_")[:2])
            total[sensor] = total.get(sensor, 0) + float(value)
        results["importance"][name] = {k: round(v, 3) for k, v in sorted(total.items(), key=lambda i: -i[1])}
        results["threshold"][name] = [
            [round(t, 2), round(precision_score(val[TARGET], p["val"] >= t), 3), round(recall_score(val[TARGET], p["val"] >= t), 3)]
            for t in np.arange(0.05, 0.96, 0.05)
        ]

    # The mistake of the first version: rows of one engine in both sets
    labelled = quiet(lambda: preprocessing.create_features(preprocessing.create_binary_target(preprocessing.calculate_rul(raw_train))))
    a, b = train_test_split(labelled, test_size=0.2, random_state=config.RANDOM_STATE, stratify=labelled[TARGET])
    for name, trainer in TRAINERS.items():
        model = quiet(trainer, a[features], a[TARGET], a["unit_number"])
        results["leak"][name] = scores(b[TARGET], model.predict_proba(b[features])[:, 1])

    # Alarm: three cycles in a row above 0.5. Validation engines run until failure.
    val = val.assign(p=probability["XGBoost"]["val"])
    engines, leads, early = [], [], 0
    for unit, group in val.groupby("unit_number"):
        above = (group["p"] >= 0.5).rolling(3).sum() >= 3
        lead = int(group["RUL"][above].max()) if above.any() else None
        leads.append(lead)
        engines.append({"unit": int(unit), "cycles": len(group), "lead": lead, "p": group["p"].round(3).tolist()[-120:]})
    results["engines"] = engines
    print("Warning before failure, cycles:", sorted(leads, key=lambda v: (v is None, v)))

    mean, std = raw_train[config.SENSOR_COLUMNS].mean(), raw_train[config.SENSOR_COLUMNS].std()
    results["constant_sensors"] = [s for s in config.SENSOR_COLUMNS if std[s] < 1e-6]
    life = raw_train.groupby("unit_number")["time_cycles"].max()
    results["life"] = sorted(int(v) for v in life)
    results["sensors"] = {}
    for unit in (1, 2, 3):
        engine = raw_train[raw_train["unit_number"] == unit]
        results["sensors"][unit] = {s: ((engine[s] - mean[s]) / std[s]).round(2).tolist() for s in ("s_4", "s_11", "s_12")}
    counts = {"train": len(train), "val": len(val), "test": len(test), "features": len(features),
              "positive_train": round(float(labelled[TARGET].mean()), 4), "positive_test": round(float(test[TARGET].mean()), 4)}
    results["counts"] = counts

    print(counts, "\nconstant sensors:", results["constant_sensors"], "\nlife:", results["life"][0], int(np.median(life)), results["life"][-1])
    for key in ("scores", "leak"):
        print(key, json.dumps(results[key], indent=1))
    print("importance", {n: list(v.items())[:6] for n, v in results["importance"].items()})
    print("threshold XGBoost", results["threshold"]["XGBoost"][::3])
    target = ROOT / "docs" / "src" / "data" / "results.json"
    target.write_text(json.dumps(results, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
