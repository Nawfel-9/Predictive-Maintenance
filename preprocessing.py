"""
Data preprocessing and feature engineering module
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
import config

def handle_missing_values(train_df, test_df):
    """Check and fill missing values"""
    print("\nChecking for Missing Values...")
    missing_train = train_df.isnull().sum().sum()
    missing_test = test_df.isnull().sum().sum()
    print(f"Missing values in training data: {missing_train}")
    print(f"Missing values in test data: {missing_test}")

    # Fill missing values within each engine (forward fill, then backward fill)
    if missing_train > 0 or missing_test > 0:
        train_df, test_df = _fill_within_engine(train_df), _fill_within_engine(test_df)
        print("✓ Missing values handled using forward/backward fill")
    
    return train_df, test_df

def _fill_within_engine(df):
    df = df.copy()
    columns = [col for col in df.columns if col != 'unit_number']
    df[columns] = df.groupby('unit_number')[columns].ffill()
    df[columns] = df.groupby('unit_number')[columns].bfill()
    return df

def calculate_rul(df):
    """Calculate RUL for each engine cycle"""
    print("\nCalculating Remaining Useful Life (RUL)...")
    max_cycles = df.groupby('unit_number')['time_cycles'].max()
    df = df.merge(max_cycles.to_frame('max_cycles'), on='unit_number')
    df['RUL'] = df['max_cycles'] - df['time_cycles']
    df.drop('max_cycles', axis=1, inplace=True)
    print(f"RUL range: {df['RUL'].min()} to {df['RUL'].max()} cycles")
    return df

def create_binary_target(df):
    """Create Binary Classification Target (Failure within threshold)"""
    print("\nCreating Binary Classification Target...")
    
    df['failure_imminent'] = (df['RUL'] <= config.FAILURE_THRESHOLD).astype(int)
    print(f"Failure threshold: {config.FAILURE_THRESHOLD} cycles")
    print(f"Class distribution:")
    print(f"  - No imminent failure (0): {(df['failure_imminent'] == 0).sum():,} ({100*(df['failure_imminent'] == 0).mean():.1f}%)")
    print(f"  - Imminent failure (1): {(df['failure_imminent'] == 1).sum():,} ({100*(df['failure_imminent'] == 1).mean():.1f}%)")
    return df

def create_features(df, window_sizes=[5, 10]):
    """
    Create advanced features from sensor data:
    - Rolling statistics (mean, std, min, max)
    - Temporal trends (rate of change)
    - Polynomial features
    """
    print("Creating rolling statistics and temporal features...")
    df_features = df.copy()
    
    # Group by unit for rolling calculations
    grouped = df_features.groupby('unit_number')
    
    for sensor in config.SENSOR_COLUMNS:
        # Rolling statistics
        for window in window_sizes:
            df_features[f'{sensor}_rolling_mean_{window}'] = grouped[sensor].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            df_features[f'{sensor}_rolling_std_{window}'] = grouped[sensor].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )
        
        # Rate of change (difference)
        df_features[f'{sensor}_diff'] = grouped[sensor].transform(lambda x: x.diff().fillna(0))
        
        # Exponential moving average
        df_features[f'{sensor}_ema'] = grouped[sensor].transform(
            lambda x: x.ewm(span=10, adjust=False).mean()
        )
    
    # The first cycle of an engine has no spread yet, so its rolling std is 0.
    # Filling from the next row would use a future measurement.
    df_features = df_features.fillna(0)
    
    return df_features

def add_test_labels(test_df, rul_df):
    """Label the official test set, whose engines stop before they fail.

    rul_df holds, for each engine in order, the cycles left after its last row.
    """
    test_df = test_df.copy()
    units = test_df['unit_number'].drop_duplicates()
    if len(units) != len(rul_df):
        raise ValueError(f"{len(units)} test engines but {len(rul_df)} RUL values")
    rul_at_end = test_df['unit_number'].map(dict(zip(units, rul_df['RUL'])))
    last_cycle = test_df.groupby('unit_number')['time_cycles'].transform('max')
    test_df['RUL'] = rul_at_end + last_cycle - test_df['time_cycles']
    test_df['failure_imminent'] = (test_df['RUL'] <= config.FAILURE_THRESHOLD).astype(int)
    return test_df

def get_feature_columns(df):
    """Return the model input columns (identifiers and targets excluded)"""
    exclude_cols = ['unit_number', 'time_cycles', 'RUL', 'failure_imminent']
    return [col for col in df.columns if col not in exclude_cols]

def split_by_engine(df, test_size=0.2):
    """Split so that every engine is entirely in one of the two sets.

    Neighbouring cycles of an engine are nearly identical (and share rolling
    windows), so splitting by row would put near-copies of the training rows
    in the validation set.
    """
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=config.RANDOM_STATE)
    train_idx, val_idx = next(splitter.split(df, groups=df['unit_number']))
    return df.iloc[train_idx].copy(), df.iloc[val_idx].copy()

def normalize_data(train_df, *other_dfs):
    """Scale features with statistics from the training engines only"""
    print("\nNormalizing Data...")
    feature_columns = get_feature_columns(train_df)
    scaler = StandardScaler().fit(train_df[feature_columns])

    scaled = []
    for df in (train_df, *other_dfs):
        df = df.copy()
        df[feature_columns] = scaler.transform(df[feature_columns])
        scaled.append(df)

    print("✓ Data normalized using StandardScaler (fitted on training engines)")
    return (*scaled, feature_columns)

def prepare_datasets(train_df, test_df, rul_df):
    """Run the full preprocessing pipeline.

    Returns (train, validation, official test, feature columns).
    """
    train_df, test_df = handle_missing_values(train_df, test_df)
    train_df = create_binary_target(calculate_rul(train_df))
    test_df = add_test_labels(test_df, rul_df)
    train_df = create_features(train_df, window_sizes=[5, 10])
    test_df = create_features(test_df, window_sizes=[5, 10])
    train_part, val_part = split_by_engine(train_df)
    return normalize_data(train_part, val_part, test_df)
