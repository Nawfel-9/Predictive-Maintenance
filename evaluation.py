"""
Model evaluation and reporting module
"""
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import config

def print_performance_comparison(results, title='MODEL PERFORMANCE COMPARISON', filename='model_metrics.csv'):
    """Print comparison table of model metrics"""
    print("\nPerformance Metrics Comparison")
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
    print(title.center(70).rstrip())
    print("=" * 70)
    print(metrics_df.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
    print("=" * 70)

    # Save metrics to CSV
    metrics_df.to_csv(f'results/{filename}', index=False)
    print(f"\n✓ Metrics saved to 'results/{filename}'")
    
    return metrics_df

def print_classification_reports(results, y_test):
    """Print detailed classification reports"""
    print("\n\nDetailed Classification Reports")
    print("─" * 70)

    for model_name in ['Random Forest', 'XGBoost']:
        print(f"\n{model_name} Classification Report:")
        print("─" * 50)
        print(classification_report(y_test, results[model_name]['predictions'],
                                    target_names=['No Failure', 'Failure']))

def print_confusion_matrices(results, y_test):
    """Print confusion matrices"""
    print("\nConfusion Matrices")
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

def analyze_feature_importance(model, feature_columns, model_name):
    """Analyze and save feature importance"""
    print(f"\n{model_name} Feature Importance")
    print("─" * 60)

    importance = pd.DataFrame({
        'feature': feature_columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\nTop 20 Most Important Features ({model_name}):")
    print("─" * 50)
    for i, row in importance.head(20).iterrows():
        bar = '█' * int(row['importance'] * 100)
        print(f"{row['feature'][:35]:35s} {row['importance']:.4f} {bar}")
    
    # Save feature importances
    filename = 'rf_feature_importance.csv' if model_name == 'Random Forest' else 'xgb_feature_importance.csv'
    importance.to_csv(f'results/{filename}', index=False)
    print(f"\n✓ Feature importance saved to 'results/{filename}'")

def print_final_summary(results, best_model, X_train, X_test, feature_columns):
    """Print final summary of the execution"""
    print("\n" + "=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)

    print(f"""
╔══════════════════════════════════════════════════════════════════════════════╗
║                    PREDICTIVE MAINTENANCE SYSTEM SUMMARY                     ║
╚══════════════════════════════════════════════════════════════════════════════╝

DATASET:
  • NASA C-MAPSS Turbofan Engine Degradation Dataset
  • Training samples: {len(X_train):,}
  • Official test samples: {len(X_test):,}
  • Features after engineering: {len(feature_columns)}

PREPROCESSING:
  • Missing value handling: Forward/Backward fill
  • Feature engineering: Rolling statistics, temporal trends, EMA
  • Normalization: StandardScaler
  • Target: Binary classification (failure within {config.FAILURE_THRESHOLD} cycles)

MODEL PERFORMANCE (official test set, all cycles):
  ┌────────────────────┬───────────┬───────────┬───────────┬───────────┐
  │ Model              │ Precision │ Recall    │ F1-Score  │ ROC-AUC   │
  ├────────────────────┼───────────┼───────────┼───────────┼───────────┤
  │ Random Forest      │ {results['Random Forest']['precision']:.4f}    │ {results['Random Forest']['recall']:.4f}    │ {results['Random Forest']['f1']:.4f}    │ {results['Random Forest']['roc_auc']:.4f}    │
  │ XGBoost            │ {results['XGBoost']['precision']:.4f}    │ {results['XGBoost']['recall']:.4f}    │ {results['XGBoost']['f1']:.4f}    │ {results['XGBoost']['roc_auc']:.4f}    │
  └────────────────────┴───────────┴───────────┴───────────┴───────────┘

BEST MODEL: {best_model}

""")
