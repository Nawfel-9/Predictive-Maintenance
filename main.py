"""
Predictive Maintenance System using NASA Turbofan Engine Degradation Dataset (C-MAPSS)
Main execution script
"""
import warnings
import time
from datetime import datetime
from sklearn.model_selection import train_test_split

import config
import data_loader
import preprocessing
import models
import evaluation

warnings.filterwarnings('ignore')

def main():
    print("=" * 80)
    print("PREDICTIVE MAINTENANCE SYSTEM")
    print("NASA Turbofan Engine Degradation Dataset (C-MAPSS)")
    print("=" * 80)

    # 1. Data Loading
    print("\n" + "=" * 80)
    print("SECTION 1: DATA LOADING AND EXPLORATION")
    print("=" * 80)
    train_df, test_df, rul_df = data_loader.load_data()
    data_loader.print_data_stats(train_df, test_df)

    # 2. Data Preprocessing
    print("\n" + "=" * 80)
    print("SECTION 2: DATA PREPROCESSING")
    print("=" * 80)
    
    # Handle missing values
    train_df, test_df = preprocessing.handle_missing_values(train_df, test_df)
    
    # Calculate RUL
    train_df = preprocessing.calculate_rul(train_df)
    
    # Create target
    train_df = preprocessing.create_binary_target(train_df)
    
    # Feature Engineering
    train_df = preprocessing.create_features(train_df, window_sizes=[5, 10])
    
    # Normalize
    train_df, feature_columns = preprocessing.normalize_data(train_df, test_df)
    
    print(f"✓ Features created!")
    print(f"  - Total features after engineering: {len(feature_columns)}")

    # 3. Train-Test Split
    print("\n" + "=" * 80)
    print("SECTION 3: DATA SPLITTING")
    print("=" * 80)
    
    X = train_df[feature_columns]
    y = train_df['failure_imminent']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=config.RANDOM_STATE, stratify=y
    )
    
    print(f"\nData Split Results:")
    print(f"{'─' * 40}")
    print(f"Training set: {len(X_train):,} samples")
    print(f"Test set: {len(X_test):,} samples")

    # 4. Model Implementation
    print("\n" + "=" * 80)
    print("SECTION 4: MODEL IMPLEMENTATION")
    print("=" * 80)
    
    results = {}
    training_times = {}
    
    # Random Forest
    start_time = time.time()
    rf_model = models.train_random_forest(X_train, y_train)
    training_times['Random Forest'] = time.time() - start_time
    results['Random Forest'] = models.evaluate_model_predictions(rf_model, X_test, y_test)
    
    # XGBoost
    start_time = time.time()
    xgb_model = models.train_xgboost(X_train, y_train)
    training_times['XGBoost'] = time.time() - start_time
    results['XGBoost'] = models.evaluate_model_predictions(xgb_model, X_test, y_test)

    # 5. Model Evaluation
    print("\n" + "=" * 80)
    print("SECTION 5: MODEL EVALUATION")
    print("=" * 80)
    
    evaluation.print_performance_comparison(results)
    evaluation.print_classification_reports(results, y_test)
    evaluation.print_confusion_matrices(results, y_test)
    
    # Best model selection
    best_model = 'XGBoost' if results['XGBoost']['f1'] > results['Random Forest']['f1'] else 'Random Forest'
    print(f"\n✓ Best performing model based on F1-Score: {best_model}")

    # 6. Model Explainability
    print("\n" + "=" * 80)
    print("SECTION 6: MODEL EXPLAINABILITY")
    print("=" * 80)
    
    evaluation.analyze_feature_importance(rf_model, feature_columns, 'Random Forest')
    evaluation.analyze_feature_importance(xgb_model, feature_columns, 'XGBoost')

    # 7. Final Summary
    evaluation.print_final_summary(results, best_model, X_train, X_test, feature_columns)
    
    print("\n" + "=" * 80)
    print("TRAINING TIME ESTIMATION")
    print("=" * 80)
    for model_name, duration in training_times.items():
        print(f"{model_name}: {duration:.2f} seconds")
    
    print(f"\nExecution completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()
