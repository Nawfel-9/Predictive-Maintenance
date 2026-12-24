import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import data_loader
import main
import preprocessing


def engines(count, truncate, seed):
    rng = np.random.default_rng(seed)
    rows, rul = [], []
    for unit in range(1, count + 1):
        life = int(rng.integers(120, 200))
        seen = life - int(rng.integers(5, 80)) if truncate else life
        wear = np.arange(1, seen + 1) / life
        block = rng.normal(size=(seen, len(config.ALL_COLUMNS)))
        block[:, 0], block[:, 1] = unit, np.arange(1, seen + 1)
        block[:, 5:10] += 4 * wear[:, None] ** 3
        rows.append(pd.DataFrame(block, columns=config.ALL_COLUMNS))
        rul.append(life - seen)
    frame = pd.concat(rows, ignore_index=True)
    frame[config.INDEX_COLUMNS] = frame[config.INDEX_COLUMNS].astype(int)
    return frame, pd.DataFrame({"RUL": rul})


def test_no_engine_is_in_two_sets_and_scaling_uses_training_only():
    train, _ = engines(20, False, 0)
    test, rul = engines(10, True, 1)
    train_part, val_part, test_part = preprocessing.prepare_datasets(train, test, rul)
    features = preprocessing.feature_columns(train_part)
    assert not set(train_part["unit_number"]) & set(val_part["unit_number"])
    assert len(train_part) + len(val_part) == len(train)
    assert np.allclose(train_part[features].mean(), 0, atol=1e-6)
    assert not np.allclose(val_part[features].mean(), 0, atol=1e-6)


def test_labels_count_the_cycles_left():
    train, _ = engines(3, False, 0)
    test, rul = engines(3, True, 1)
    assert preprocessing.add_labels(train).groupby("unit_number")["RUL"].last().tolist() == [0, 0, 0]
    labelled = preprocessing.add_labels(test, dict(zip([1, 2, 3], rul["RUL"])))
    assert labelled.groupby("unit_number")["RUL"].last().tolist() == rul["RUL"].tolist()
    assert (labelled["failure_imminent"] == (labelled["RUL"] <= config.FAILURE_THRESHOLD)).all()


def test_features_do_not_use_future_rows():
    frame, _ = engines(2, False, 0)
    full = preprocessing.create_features(frame)
    pd.testing.assert_frame_equal(full.iloc[:50], preprocessing.create_features(frame.iloc[:50]))


def test_features_do_not_mix_engines():
    frame, _ = engines(2, False, 0)
    second = frame[frame["unit_number"] == 2]
    full = preprocessing.create_features(frame)
    pd.testing.assert_frame_equal(full.loc[second.index], preprocessing.create_features(second))


def test_main_runs(tmp_path, monkeypatch, capsys):
    train, _ = engines(20, False, 0)
    test, rul = engines(10, True, 1)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data_loader, "load_data", lambda: (train, test, rul))
    main.main()
    assert "Official test, last cycle of each engine" in capsys.readouterr().out
    assert len(pd.read_csv("results/test_last_cycle_metrics.csv")) == 2
