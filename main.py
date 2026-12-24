"""
Predictive Maintenance System using NASA Turbofan Engine Degradation Dataset (C-MAPSS)
Main execution script
"""
import warnings
import time
from datetime import datetime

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
    
    train_part, val_part, test_part, feature_columns = preprocessing.prepare_datasets(train_df, test_df, rul_df)

    print(f"✓ Features created!")
    print(f"  - Total features after engineering: {len(feature_columns)}")

    # 3. Train-Validation Split
    print("\n" + "=" * 80)
    print("SECTION 3: DATA SPLITTING (BY ENGINE)")
    print("=" * 80)

    X_train, y_train = train_part[feature_columns], train_part['failure_imminent']
    X_val, y_val = val_part[feature_columns], val_part['failure_imminent']
    X_test, y_test = test_part[feature_columns], test_part['failure_imminent']
    is_last_cycle = ~test_part['unit_number'].duplicated(keep='last')

    print(f"\nData Split Results:")
    print(f"{'─' * 40}")
    for name, part in [('Training set', train_part), ('Validation set', val_part), ('Official test set', test_part)]:
        print(f"{name}: {len(part):,} samples from {part['unit_number'].nunique()} engines")

    # 4. Model Implementation
    print("\n" + "=" * 80)
    print("SECTION 4: MODEL IMPLEMENTATION")
    print("=" * 80)
    
    val_results = {}
    results = {}
    last_cycle_results = {}
    training_times = {}
    
    # Random Forest
    start_time = time.time()
    rf_model = models.train_random_forest(X_train, y_train, train_part['unit_number'])
    training_times['Random Forest'] = time.time() - start_time
    
    # XGBoost
    start_time = time.time()
    xgb_model = models.train_xgboost(X_train, y_train, train_part['unit_number'])
    training_times['XGBoost'] = time.time() - start_time

    for name, model in [('Random Forest', rf_model), ('XGBoost', xgb_model)]:
        val_results[name] = models.evaluate_model_predictions(model, X_val, y_val)
        results[name] = models.evaluate_model_predictions(model, X_test, y_test)
        last_cycle_results[name] = models.evaluate_model_predictions(
            model, X_test[is_last_cycle], y_test[is_last_cycle]
        )

    # 5. Model Evaluation
    print("\n" + "=" * 80)
    print("SECTION 5: MODEL EVALUATION")
    print("=" * 80)
    
    evaluation.print_performance_comparison(
        val_results, 'VALIDATION ENGINES (20% OF TRAINING ENGINES)', 'validation_metrics.csv')
    evaluation.print_performance_comparison(
        results, 'OFFICIAL TEST SET, ALL CYCLES', 'model_metrics.csv')
    evaluation.print_performance_comparison(
        last_cycle_results, 'OFFICIAL TEST SET, LAST CYCLE OF EACH ENGINE', 'test_last_cycle_metrics.csv')
    evaluation.print_classification_reports(results, y_test)
    evaluation.print_confusion_matrices(results, y_test)
    
    # Best model selection (on validation engines, so the test set stays untouched)
    best_model = 'XGBoost' if val_results['XGBoost']['f1'] > val_results['Random Forest']['f1'] else 'Random Forest'
    print(f"\n✓ Best model based on validation F1-Score: {best_model}")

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
