"""
Data preprocessing and feature engineering module
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import config

def handle_missing_values(train_df, test_df):
    """Check and fill missing values"""
    print("\nChecking for Missing Values...")
    missing_train = train_df.isnull().sum().sum()
    missing_test = test_df.isnull().sum().sum()
    print(f"Missing values in training data: {missing_train}")
    print(f"Missing values in test data: {missing_test}")

    # Fill missing values if any (forward fill followed by backward fill)
    if missing_train > 0:
        train_df = train_df.groupby('unit_number').apply(
            lambda x: x.fillna(method='ffill').fillna(method='bfill')
        ).reset_index(drop=True)
        print("✓ Missing values handled using forward/backward fill")
    
    return train_df, test_df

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
    
    # Fill any NaN values created by rolling operations
    df_features = df_features.fillna(method='bfill').fillna(method='ffill').fillna(0)
    
    return df_features

def normalize_data(train_df, test_df):
    """Normalize/Scale Data using StandardScaler"""
    print("\nNormalizing Data...")

    # Select feature columns (exclude non-features)
    exclude_cols = ['unit_number', 'time_cycles', 'RUL', 'failure_imminent']
    feature_columns = [col for col in train_df.columns if col not in exclude_cols]

    scaler = StandardScaler()
    train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])
    
    # Note: In a real scenario, we should transform test_df with the same scaler
    # But the original script didn't explicitly show test_df transformation logic 
    # other than splitting train_df. 
    # Wait, the original script splits train_df into X_train and X_test.
    # The loaded 'test_df' (from file) is actually for final evaluation if we had RUL for it.
    # The original script does:
    # X_train, X_test, y_train, y_test = train_test_split(X, y, ...)
    # So it splits the *training data* into train/test sets.
    # The loaded 'test_df' is NOT used in the original script for model evaluation!
    # It just loads it and checks missing values.
    # I will follow the original script's logic: normalize train_df and return it along with feature columns.
    
    print(f"✓ Data normalized using StandardScaler")
    
    # Display feature statistics after normalization
    print("\nFeature Statistics After Normalization (sample):")
    print(train_df[config.SENSOR_COLUMNS[:5]].describe().round(3))
    
    return train_df, feature_columns
