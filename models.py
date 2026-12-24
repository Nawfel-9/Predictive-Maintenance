"""
Model training and prediction module
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score)
import config

def train_random_forest(X_train, y_train, groups):
    """Train Random Forest Classifier. groups holds the engine of each row."""
    print("\nTraining Random Forest model...")
    
    rf_params = {
        'n_estimators': 100,
        'max_depth': 15,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'max_features': 'sqrt',
        'class_weight': 'balanced',
        'random_state': config.RANDOM_STATE,
        'n_jobs': -1
    }

    print("Hyperparameters:")
    for param, value in rf_params.items():
        print(f"  - {param}: {value}")

    rf_model = RandomForestClassifier(**rf_params)
    rf_model.fit(X_train, y_train)
    print("✓ Random Forest training complete!")
    
    # Cross-validation
    print("\nPerforming 5-fold Cross-Validation (grouped by engine)...")
    rf_cv_scores = cross_val_score(rf_model, X_train, y_train, groups=groups, cv=GroupKFold(5), scoring='f1')
    print(f"CV F1-Scores: {rf_cv_scores.round(4)}")
    print(f"Mean CV F1-Score: {rf_cv_scores.mean():.4f} (+/- {rf_cv_scores.std() * 2:.4f})")
    
    return rf_model

def train_xgboost(X_train, y_train, groups):
    """Train XGBoost Classifier. groups holds the engine of each row."""
    print("\nTraining XGBoost model...")
    
    # Calculate scale_pos_weight for imbalanced data
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    xgb_params = {
        'n_estimators': 150,
        'max_depth': 8,
        'learning_rate': 0.1,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 3,
        'gamma': 0.1,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'scale_pos_weight': scale_pos_weight,
        'random_state': config.RANDOM_STATE,
        'eval_metric': 'logloss'
    }

    print("Hyperparameters:")
    for param, value in xgb_params.items():
        print(f"  - {param}: {value}")

    xgb_model = xgb.XGBClassifier(**xgb_params)
    xgb_model.fit(X_train, y_train, verbose=False)
    print("✓ XGBoost training complete!")
    
    # Cross-validation
    print("\nPerforming 5-fold Cross-Validation (grouped by engine)...")
    xgb_cv_scores = cross_val_score(xgb_model, X_train, y_train, groups=groups, cv=GroupKFold(5), scoring='f1')
    print(f"CV F1-Scores: {xgb_cv_scores.round(4)}")
    print(f"Mean CV F1-Score: {xgb_cv_scores.mean():.4f} (+/- {xgb_cv_scores.std() * 2:.4f})")
    
    return xgb_model

def evaluate_model_predictions(model, X_test, y_test):
    """Generate predictions and calculate metrics"""
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    
    return {
        'model': model,
        'predictions': predictions,
        'probabilities': probabilities,
        'accuracy': accuracy_score(y_test, predictions),
        'precision': precision_score(y_test, predictions, zero_division=0),
        'recall': recall_score(y_test, predictions),
        'f1': f1_score(y_test, predictions),
        'roc_auc': roc_auc_score(y_test, probabilities)
    }
