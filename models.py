"""The two models, their settings and their scores."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score
from xgboost import XGBClassifier

import config
from preprocessing import feature_columns

TARGET = "failure_imminent"


def random_forest(positive_weight):
    return RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",  # does the work of positive_weight
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )


def xgboost(positive_weight):
    return XGBClassifier(
        n_estimators=150,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=1.0,
        scale_pos_weight=positive_weight,
        random_state=config.RANDOM_STATE,
        eval_metric="logloss",
    )


MODELS = {"Random Forest": random_forest, "XGBoost": xgboost}


def train(name, data):
    """Trains one of the MODELS. Failures are rare, so they are given more weight."""
    answers = data[TARGET]
    model = MODELS[name]((answers == 0).sum() / (answers == 1).sum())
    return model.fit(data[feature_columns(data)], answers)


def cross_validate(model, data):
    """F1 on five groups of engines, each predicted by a model trained on the others."""
    return cross_val_score(
        model, data[feature_columns(data)], data[TARGET], groups=data["unit_number"], cv=GroupKFold(5), scoring="f1"
    )


def failure_probability(model, data):
    return model.predict_proba(data[feature_columns(data)])[:, 1]


def score(answers, probability):
    predicted = probability >= 0.5
    return {
        "Accuracy": accuracy_score(answers, predicted),
        "Precision": precision_score(answers, predicted, zero_division=0),
        "Recall": recall_score(answers, predicted),
        "F1-Score": f1_score(answers, predicted),
        "ROC-AUC": roc_auc_score(answers, probability),
    }
