"""From the raw measurements to the tables given to the models."""
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

import config

WINDOWS = (5, 10)


def add_labels(df, cycles_left_at_end=0):
    """
    Adds RUL, the number of cycles left, and failure_imminent.

    Training engines run until they fail, so 0 cycles are left after their last row.
    Test engines stop earlier: cycles_left_at_end then gives a number for each engine.
    """
    last_cycle = df.groupby("unit_number")["time_cycles"].transform("max")
    if not isinstance(cycles_left_at_end, int):
        cycles_left_at_end = df["unit_number"].map(cycles_left_at_end)
    rul = last_cycle - df["time_cycles"] + cycles_left_at_end
    return df.assign(RUL=rul, failure_imminent=(rul <= config.FAILURE_THRESHOLD).astype(int))


def create_features(df):
    """
    Adds, for each sensor, its recent mean and spread, its last change and its smoothed value.

    Only the current and earlier cycles of the same engine are used.
    """
    sensors = df[config.SENSOR_COLUMNS]
    engines = sensors.groupby(df["unit_number"])
    added = {}
    for window in WINDOWS:
        rolling = engines.rolling(window, min_periods=1)
        added[f"rolling_mean_{window}"] = rolling.mean().droplevel(0)
        added[f"rolling_std_{window}"] = rolling.std().droplevel(0)
    added["diff"] = engines.diff()
    added["ema"] = engines.ewm(span=10, adjust=False).mean().droplevel(0)
    features = {
        f"{sensor}_{name}": values[sensor] for sensor in config.SENSOR_COLUMNS for name, values in added.items()
    }
    # The first cycle of an engine has no change and no spread yet: they are 0.
    return pd.concat([df, pd.DataFrame(features).fillna(0)], axis=1)


def feature_columns(df):
    """The inputs of the models, without identifiers and answers."""
    return [column for column in df.columns if column not in ("unit_number", "time_cycles", "RUL", "failure_imminent")]


def split_by_engine(df, test_size=0.2):
    """
    Splits so that every engine is entirely in one of the two sets.

    Neighbouring cycles of an engine are nearly identical, so splitting by row would
    put near-copies of the training rows in the validation set.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config.RANDOM_STATE)
    train, validation = next(splitter.split(df, groups=df["unit_number"]))
    return df.iloc[train].copy(), df.iloc[validation].copy()


def scale(train, *others):
    """
    Centers each feature, with the statistics of the training engines only.

    The models compare 32-bit numbers. Without this, small changes of a sensor around a
    large value, such as 2388.02 and 2388.03, would be partly lost.
    """
    columns = feature_columns(train)
    scaler = StandardScaler().fit(train[columns])
    return [df.assign(**dict(zip(columns, scaler.transform(df[columns]).T))) for df in (train, *others)]


def prepare_datasets(train_df, test_df, rul_df):
    """Returns the training, validation and official test sets, with labels and scaled features."""
    test_engines = test_df["unit_number"].drop_duplicates()
    if len(test_engines) != len(rul_df):
        raise ValueError(f"{len(test_engines)} test engines but {len(rul_df)} RUL values")
    train, validation = split_by_engine(create_features(add_labels(train_df)))
    test = create_features(add_labels(test_df, dict(zip(test_engines, rul_df["RUL"]))))
    return scale(train, validation, test)
