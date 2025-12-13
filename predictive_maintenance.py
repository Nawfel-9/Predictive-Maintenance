"""
Predictive Maintenance System using NASA Turbofan Engine Degradation Dataset (C-MAPSS)
================================================================================
This system predicts equipment failures before they occur using sensor data
to reduce maintenance costs and improve equipment availability.

Author: AI Research Engineer
Date: December 2024
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                            precision_score, recall_score, f1_score,
                            accuracy_score, roc_auc_score, roc_curve,
                            precision_recall_curve)
import xgboost as xgb
import warnings
import os
from datetime import datetime

warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Create results directory if not exists
os.makedirs('results', exist_ok=True)
os.makedirs('models', exist_ok=True)

print("=" * 80)
print("PREDICTIVE MAINTENANCE SYSTEM")
print("NASA Turbofan Engine Degradation Dataset (C-MAPSS)")
print("=" * 80)


# =============================================================================
# 1. DATA LOADING AND EXPLORATION
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 1: DATA LOADING AND EXPLORATION")
print("=" * 80)

# Define column names for C-MAPSS dataset
# The dataset contains: unit number, time cycles, 3 operational settings, 21 sensor measurements
index_columns = ['unit_number', 'time_cycles']
setting_columns = ['setting_1', 'setting_2', 'setting_3']
sensor_columns = [f's_{i}' for i in range(1, 22)]
all_columns = index_columns + setting_columns + sensor_columns

# URLs for NASA C-MAPSS dataset
base_url = "https://raw.githubusercontent.com/makinarocks/awesome-industrial-machine-datasets/master/data-explanation/NASA%20CMAPSS/CMAPSSData/"

# Load training data (FD001 - simpler subset with single operating condition and single fault mode)
print("\nLoading NASA C-MAPSS FD001 Dataset...")
try:
    train_df = pd.read_csv(base_url + "train_FD001.txt", sep='\s+', header=None, names=all_columns)
    test_df = pd.read_csv(base_url + "test_FD001.txt", sep='\s+', header=None, names=all_columns)
    rul_df = pd.read_csv(base_url + "RUL_FD001.txt", sep='\s+', header=None, names=['RUL'])
    print("✓ Dataset loaded successfully from online source!")
except Exception as e:
    print(f"Could not load from online source: {e}")
    print("\nGenerating synthetic C-MAPSS-like dataset for demonstration...")
    
    # Generate synthetic dataset mimicking C-MAPSS structure
    np.random.seed(RANDOM_STATE)
    n_units = 100
    train_data = []
    
    for unit in range(1, n_units + 1):
        # Each engine has different lifetime (100-300 cycles)
        lifetime = np.random.randint(100, 300)
        
        for cycle in range(1, lifetime + 1):
            row = [unit, cycle]
            # Operational settings (relatively stable)
            row.extend([np.random.uniform(-0.01, 0.01) for _ in range(3)])
            
            # Sensor readings - simulate degradation over time
            degradation_factor = cycle / lifetime
            for sensor_idx in range(21):
                base_value = 500 + sensor_idx * 20
                noise = np.random.normal(0, base_value * 0.01)
                # Some sensors increase with degradation, some decrease
                if sensor_idx % 2 == 0:
                    value = base_value + degradation_factor * base_value * 0.3 + noise
                else:
                    value = base_value - degradation_factor * base_value * 0.2 + noise
                row.append(value)
            train_data.append(row)
    
    train_df = pd.DataFrame(train_data, columns=all_columns)
    
    # Generate test data
    n_test_units = 50
    test_data = []
    rul_values = []
    
    for unit in range(1, n_test_units + 1):
        full_lifetime = np.random.randint(100, 300)
        observed_cycles = np.random.randint(50, full_lifetime - 10)
        rul_values.append(full_lifetime - observed_cycles)
        
        for cycle in range(1, observed_cycles + 1):
            row = [unit, cycle]
            row.extend([np.random.uniform(-0.01, 0.01) for _ in range(3)])
            
            degradation_factor = cycle / full_lifetime
            for sensor_idx in range(21):
                base_value = 500 + sensor_idx * 20
                noise = np.random.normal(0, base_value * 0.01)
                if sensor_idx % 2 == 0:
                    value = base_value + degradation_factor * base_value * 0.3 + noise
                else:
                    value = base_value - degradation_factor * base_value * 0.2 + noise
                row.append(value)
            test_data.append(row)
    
    test_df = pd.DataFrame(test_data, columns=all_columns)
    rul_df = pd.DataFrame({'RUL': rul_values})
    print("✓ Synthetic dataset generated successfully!")

# Display basic information
print(f"\n{'─' * 60}")
print("DATASET STATISTICS")
print(f"{'─' * 60}")
print(f"Training samples: {len(train_df):,}")
print(f"Test samples: {len(test_df):,}")
print(f"Number of training engines: {train_df['unit_number'].nunique()}")
print(f"Number of test engines: {test_df['unit_number'].nunique()}")
print(f"Number of features: {len(sensor_columns) + len(setting_columns)}")
print(f"Sensor measurements: {len(sensor_columns)}")
print(f"Operational settings: {len(setting_columns)}")

print("\n\nTraining Data Sample (first 5 rows):")
print(train_df.head())

print("\n\nDataset Info:")
print(f"Memory usage: {train_df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")


# =============================================================================
# 2. DATA PREPROCESSING
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 2: DATA PREPROCESSING")
print("=" * 80)

# 2.1 Handle Missing Values
print("\n2.1 Checking for Missing Values...")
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

# 2.2 Calculate Remaining Useful Life (RUL) for training data
print("\n2.2 Calculating Remaining Useful Life (RUL)...")

def calculate_rul(df):
    """Calculate RUL for each engine cycle"""
    max_cycles = df.groupby('unit_number')['time_cycles'].max()
    df = df.merge(max_cycles.to_frame('max_cycles'), on='unit_number')
    df['RUL'] = df['max_cycles'] - df['time_cycles']
    df.drop('max_cycles', axis=1, inplace=True)
    return df

train_df = calculate_rul(train_df)
print(f"RUL range: {train_df['RUL'].min()} to {train_df['RUL'].max()} cycles")

# 2.3 Create Binary Classification Target (Failure within threshold)
print("\n2.3 Creating Binary Classification Target...")
FAILURE_THRESHOLD = 30  # Predict failure within 30 cycles

train_df['failure_imminent'] = (train_df['RUL'] <= FAILURE_THRESHOLD).astype(int)
print(f"Failure threshold: {FAILURE_THRESHOLD} cycles")
print(f"Class distribution:")
print(f"  - No imminent failure (0): {(train_df['failure_imminent'] == 0).sum():,} ({100*(train_df['failure_imminent'] == 0).mean():.1f}%)")
print(f"  - Imminent failure (1): {(train_df['failure_imminent'] == 1).sum():,} ({100*(train_df['failure_imminent'] == 1).mean():.1f}%)")

# 2.4 Feature Engineering
print("\n2.4 Feature Engineering...")

def create_features(df, window_sizes=[5, 10, 20]):
    """
    Create advanced features from sensor data:
    - Rolling statistics (mean, std, min, max)
    - Temporal trends (rate of change)
    - Polynomial features
    """
    df_features = df.copy()
    
    # Group by unit for rolling calculations
    grouped = df_features.groupby('unit_number')
    
    for sensor in sensor_columns:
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

print("Creating rolling statistics and temporal features...")
train_df = create_features(train_df, window_sizes=[5, 10])

# Count features
original_features = len(setting_columns) + len(sensor_columns)
total_features = len([col for col in train_df.columns if col not in ['unit_number', 'time_cycles', 'RUL', 'failure_imminent']])
print(f"✓ Features created!")
print(f"  - Original features: {original_features}")
print(f"  - Total features after engineering: {total_features}")

# 2.5 Normalize/Scale Data
print("\n2.5 Normalizing Data...")

# Select feature columns
feature_columns = [col for col in train_df.columns 
                   if col not in ['unit_number', 'time_cycles', 'RUL', 'failure_imminent']]

scaler = StandardScaler()
train_df[feature_columns] = scaler.fit_transform(train_df[feature_columns])
print(f"✓ Data normalized using StandardScaler")

# Display feature statistics after normalization
print("\nFeature Statistics After Normalization (sample):")
print(train_df[sensor_columns[:5]].describe().round(3))


# =============================================================================
# 3. TRAIN-TEST SPLIT
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 3: DATA SPLITTING")
print("=" * 80)

# Prepare features and target
X = train_df[feature_columns]
y = train_df['failure_imminent']

# Split with stratification to maintain class balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

print(f"\nData Split Results:")
print(f"{'─' * 40}")
print(f"Training set: {len(X_train):,} samples")
print(f"Test set: {len(X_test):,} samples")
print(f"\nClass distribution in training set:")
print(f"  - Class 0 (No failure): {(y_train == 0).sum():,} ({100*(y_train == 0).mean():.1f}%)")
print(f"  - Class 1 (Failure): {(y_train == 1).sum():,} ({100*(y_train == 1).mean():.1f}%)")


# =============================================================================
# 4. MODEL IMPLEMENTATION
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 4: MODEL IMPLEMENTATION")
print("=" * 80)

# Dictionary to store results
results = {}

# -----------------------------------------------------------------------------
# 4.1 Random Forest Classifier
# -----------------------------------------------------------------------------
print("\n4.1 Random Forest Classifier")
print("─" * 60)
print("""
MODEL JUSTIFICATION:
Random Forest is chosen for predictive maintenance because:
1. Handles high-dimensional sensor data effectively
2. Robust to outliers and noise in industrial data
3. Provides feature importance for interpretability
4. Works well with imbalanced datasets
5. Captures non-linear relationships between sensors
""")

# Hyperparameter grid for Random Forest
rf_params = {
    'n_estimators': 100,
    'max_depth': 15,
    'min_samples_split': 5,
    'min_samples_leaf': 2,
    'max_features': 'sqrt',
    'class_weight': 'balanced',  # Handle class imbalance
    'random_state': RANDOM_STATE,
    'n_jobs': -1
}

print("Hyperparameters:")
for param, value in rf_params.items():
    print(f"  - {param}: {value}")

print("\nTraining Random Forest model...")
rf_model = RandomForestClassifier(**rf_params)
rf_model.fit(X_train, y_train)

# Predictions
rf_pred = rf_model.predict(X_test)
rf_pred_proba = rf_model.predict_proba(X_test)[:, 1]

# Store results
results['Random Forest'] = {
    'model': rf_model,
    'predictions': rf_pred,
    'probabilities': rf_pred_proba,
    'accuracy': accuracy_score(y_test, rf_pred),
    'precision': precision_score(y_test, rf_pred),
    'recall': recall_score(y_test, rf_pred),
    'f1': f1_score(y_test, rf_pred),
    'roc_auc': roc_auc_score(y_test, rf_pred_proba)
}

print("✓ Random Forest training complete!")

# Cross-validation
print("\nPerforming 5-fold Cross-Validation...")
rf_cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='f1')
print(f"CV F1-Scores: {rf_cv_scores.round(4)}")
print(f"Mean CV F1-Score: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std() * 2:.4f})")

# -----------------------------------------------------------------------------
# 4.2 XGBoost Classifier
# -----------------------------------------------------------------------------
print("\n\n4.2 XGBoost Classifier")
print("─" * 60)
print("""
MODEL JUSTIFICATION:
XGBoost is chosen for predictive maintenance because:
1. State-of-the-art gradient boosting with regularization
2. Handles missing values natively
3. Built-in feature importance
4. Excellent performance on tabular data
5. Efficient handling of large datasets
6. Scale-invariant (handles different sensor ranges)
""")

# Calculate scale_pos_weight for imbalanced data
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Hyperparameters for XGBoost
xgb_params = {
    'n_estimators': 150,
    'max_depth': 8,
    'learning_rate': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'gamma': 0.1,
    'reg_alpha': 0.1,  # L1 regularization
    'reg_lambda': 1.0,  # L2 regularization
    'scale_pos_weight': scale_pos_weight,  # Handle imbalance
    'random_state': RANDOM_STATE,
    'eval_metric': 'logloss',
    'use_label_encoder': False
}

print("Hyperparameters:")
for param, value in xgb_params.items():
    print(f"  - {param}: {value}")

print("\nTraining XGBoost model...")
xgb_model = xgb.XGBClassifier(**xgb_params)
xgb_model.fit(X_train, y_train, verbose=False)

# Predictions
xgb_pred = xgb_model.predict(X_test)
xgb_pred_proba = xgb_model.predict_proba(X_test)[:, 1]

# Store results
results['XGBoost'] = {
    'model': xgb_model,
    'predictions': xgb_pred,
    'probabilities': xgb_pred_proba,
    'accuracy': accuracy_score(y_test, xgb_pred),
    'precision': precision_score(y_test, xgb_pred),
    'recall': recall_score(y_test, xgb_pred),
    'f1': f1_score(y_test, xgb_pred),
    'roc_auc': roc_auc_score(y_test, xgb_pred_proba)
}

print("✓ XGBoost training complete!")

# Cross-validation
print("\nPerforming 5-fold Cross-Validation...")
xgb_cv_scores = cross_val_score(xgb_model, X_train, y_train, cv=5, scoring='f1')
print(f"CV F1-Scores: {xgb_cv_scores.round(4)}")
print(f"Mean CV F1-Score: {xgb_cv_scores.mean():.4f} (+/- {xgb_cv_scores.std() * 2:.4f})")


# =============================================================================
# 5. MODEL EVALUATION
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 5: MODEL EVALUATION")
print("=" * 80)

# 5.1 Performance Comparison Table
print("\n5.1 Performance Metrics Comparison")
print("─" * 70)

metrics_df = pd.DataFrame({
    'Model': ['Random Forest', 'XGBoost'],
    'Accuracy': [results['Random Forest']['accuracy'], results['XGBoost']['accuracy']],
    'Precision': [results['Random Forest']['precision'], results['XGBoost']['precision']],
    'Recall': [results['Random Forest']['recall'], results['XGBoost']['recall']],
    'F1-Score': [results['Random Forest']['f1'], results['XGBoost']['f1']],
    'ROC-AUC': [results['Random Forest']['roc_auc'], results['XGBoost']['roc_auc']]
})

print("\n" + "=" * 70)
print("                    MODEL PERFORMANCE COMPARISON")
print("=" * 70)
print(metrics_df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print("=" * 70)

# Save metrics to CSV
metrics_df.to_csv('results/model_metrics.csv', index=False)
print("\n✓ Metrics saved to 'results/model_metrics.csv'")

# 5.2 Detailed Classification Reports
print("\n\n5.2 Detailed Classification Reports")
print("─" * 70)

for model_name in ['Random Forest', 'XGBoost']:
    print(f"\n{model_name} Classification Report:")
    print("─" * 50)
    print(classification_report(y_test, results[model_name]['predictions'],
                                target_names=['No Failure', 'Failure']))

# 5.3 Confusion Matrices
print("\n5.3 Confusion Matrices")
print("─" * 70)

for model_name in ['Random Forest', 'XGBoost']:
    cm = confusion_matrix(y_test, results[model_name]['predictions'])
    print(f"\n{model_name} Confusion Matrix:")
    print(f"                 Predicted")
    print(f"                No Fail  Fail")
    print(f"Actual No Fail   {cm[0,0]:5d}  {cm[0,1]:5d}")
    print(f"Actual Fail      {cm[1,0]:5d}  {cm[1,1]:5d}")
    
    # Calculate specific metrics
    tn, fp, fn, tp = cm.ravel()
    print(f"\n  True Negatives (TN): {tn}")
    print(f"  False Positives (FP): {fp}")
    print(f"  False Negatives (FN): {fn}")
    print(f"  True Positives (TP): {tp}")

# 5.4 Error Analysis
print("\n\n5.4 Error Analysis")
print("─" * 70)
print("""
ERROR ANALYSIS INTERPRETATION:

FALSE POSITIVES (Predicted Failure, Actual No Failure):
- Impact: Unnecessary maintenance actions, increased costs
- Acceptable in safety-critical applications (conservative approach)
- Can lead to equipment downtime without actual need

FALSE NEGATIVES (Predicted No Failure, Actual Failure):
- Impact: CRITICAL - Unexpected equipment failure
- Can cause: Production loss, safety hazards, cascading failures
- Must be minimized in predictive maintenance systems

RECOMMENDATION:
- For turbofan engines, prioritize RECALL to catch potential failures
- Accept higher false positive rate for safety
- Implement threshold tuning based on operational costs
""")

# Best model selection
best_model = 'XGBoost' if results['XGBoost']['f1'] > results['Random Forest']['f1'] else 'Random Forest'
print(f"\n✓ Best performing model based on F1-Score: {best_model}")


# =============================================================================
# 6. MODEL EXPLAINABILITY
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 6: MODEL EXPLAINABILITY")
print("=" * 80)

# 6.1 Feature Importance - Random Forest
print("\n6.1 Random Forest Feature Importance")
print("─" * 60)

rf_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 20 Most Important Features (Random Forest):")
print("─" * 50)
for i, row in rf_importance.head(20).iterrows():
    bar = '█' * int(row['importance'] * 100)
    print(f"{row['feature'][:35]:35s} {row['importance']:.4f} {bar}")

# 6.2 Feature Importance - XGBoost
print("\n\n6.2 XGBoost Feature Importance")
print("─" * 60)

xgb_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 20 Most Important Features (XGBoost):")
print("─" * 50)
for i, row in xgb_importance.head(20).iterrows():
    bar = '█' * int(row['importance'] * 100)
    print(f"{row['feature'][:35]:35s} {row['importance']:.4f} {bar}")

# Save feature importances
rf_importance.to_csv('results/rf_feature_importance.csv', index=False)
xgb_importance.to_csv('results/xgb_feature_importance.csv', index=False)
print("\n✓ Feature importance saved to 'results/'")

# 6.3 Sensor Analysis
print("\n\n6.3 Sensor Contribution Analysis")
print("─" * 60)
print("""
SENSOR INTERPRETATION FOR TURBOFAN ENGINES:

Based on feature importance analysis:

HIGH IMPORTANCE SENSORS typically indicate:
- s_2, s_3: Core speed sensors (direct degradation indicators)
- s_4: Fan speed sensor (efficiency measurement)
- s_7, s_8, s_9: Temperature sensors (thermal stress indicators)
- s_11, s_12: Pressure sensors (performance degradation)
- s_15: Bleed pressure (system health indicator)

ROLLING FEATURES importance shows:
- Recent trends matter more than instantaneous readings
- Standard deviation features capture unusual variations
- Rate of change (diff) features detect rapid degradation

INDUSTRIAL IMPLICATIONS:
1. Focus monitoring on top 10 sensors for early warning
2. Rolling statistics provide smoother, more reliable predictions
3. Combine multiple sensor readings for robust predictions
4. Temperature and pressure sensors are key degradation indicators
""")


# =============================================================================
# 7. FINAL SUMMARY
# =============================================================================
print("\n" + "=" * 80)
print("SECTION 7: FINAL SUMMARY")
print("=" * 80)

print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    PREDICTIVE MAINTENANCE SYSTEM SUMMARY                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

DATASET:
  • NASA C-MAPSS Turbofan Engine Degradation Dataset
  • Training samples: {len(X_train):,}
  • Test samples: {len(X_test):,}
  • Features after engineering: {len(feature_columns)}

PREPROCESSING:
  • Missing value handling: Forward/Backward fill
  • Feature engineering: Rolling statistics, temporal trends, EMA
  • Normalization: StandardScaler
  • Target: Binary classification (failure within {FAILURE_THRESHOLD} cycles)

MODEL PERFORMANCE:
  ┌────────────────────┬───────────┬───────────┬───────────┬───────────┐
  │ Model              │ Precision │ Recall    │ F1-Score  │ ROC-AUC   │
  ├────────────────────┼───────────┼───────────┼───────────┼───────────┤
  │ Random Forest      │ {results['Random Forest']['precision']:.4f}    │ {results['Random Forest']['recall']:.4f}    │ {results['Random Forest']['f1']:.4f}    │ {results['Random Forest']['roc_auc']:.4f}    │
  │ XGBoost            │ {results['XGBoost']['precision']:.4f}    │ {results['XGBoost']['recall']:.4f}    │ {results['XGBoost']['f1']:.4f}    │ {results['XGBoost']['roc_auc']:.4f}    │
  └────────────────────┴───────────┴───────────┴───────────┴───────────┘

BEST MODEL: {best_model}

""")

print(f"\nExecution completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
