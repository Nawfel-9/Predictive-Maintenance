import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture
def modules(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # config.py creates folders in the working directory
    import config
    import data_loader
    import main
    import preprocessing
    (tmp_path / "results").mkdir(exist_ok=True)
    return config, data_loader, main, preprocessing


def engines(config, count, truncate, seed):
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


def test_no_engine_is_in_two_sets_and_scaler_uses_training_only(modules):
    config, _, _, preprocessing = modules
    train, _ = engines(config, 20, False, 0)
    test, rul = engines(config, 10, True, 1)
    train_part, val_part, test_part, features = preprocessing.prepare_datasets(train, test, rul)
    assert not set(train_part["unit_number"]) & set(val_part["unit_number"])
    assert len(train_part) + len(val_part) == len(train)
    assert np.allclose(train_part[features].mean(), 0, atol=1e-6)
    assert not np.allclose(val_part[features].mean(), 0, atol=1e-6)
    last = test_part.groupby("unit_number")["RUL"].last()
    assert last.tolist() == rul["RUL"].tolist()


def test_features_do_not_use_future_rows(modules):
    config, _, _, preprocessing = modules
    frame, _ = engines(config, 2, False, 0)
    full = preprocessing.create_features(frame)
    cut = preprocessing.create_features(frame.iloc[:50])
    pd.testing.assert_frame_equal(full.iloc[:50], cut)


def test_missing_values_stay_within_an_engine(modules):
    config, _, _, preprocessing = modules
    frame, _ = engines(config, 2, False, 0)
    first_of_second = frame.index[frame["unit_number"] == 2][0]
    frame.loc[first_of_second, "s_1"] = np.nan
    filled, _ = preprocessing.handle_missing_values(frame, frame)
    assert filled.loc[first_of_second, "s_1"] == frame.loc[first_of_second + 1, "s_1"]


def test_main_runs(modules, monkeypatch, capsys):
    config, data_loader, main, _ = modules
    train, _ = engines(config, 20, False, 0)
    test, rul = engines(config, 10, True, 1)
    monkeypatch.setattr(data_loader, "load_data", lambda: (train, test, rul))
    main.main()
    assert "OFFICIAL TEST SET" in capsys.readouterr().out
    assert Path("results/test_last_cycle_metrics.csv").exists()
