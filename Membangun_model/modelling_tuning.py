"""
modelling_tuning.py
Pelatihan model dengan hyperparameter tuning menggunakan MLflow manual logging.
Tingkat Advanced: menggunakan DagsHub sebagai remote tracking + minimal 2 artefak tambahan.

Jalankan dengan:
    python modelling_tuning.py
"""

import os
import json
import pickle
import logging
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)
import dagshub

warnings.filterwarnings('ignore')

# Konfigurasi logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_preprocessed_data(data_dir: str = 'heart_disease_preprocessing'):
    """Memuat data hasil preprocessing."""
    logger.info(f"Memuat data dari: {data_dir}")
    X_train = pd.read_csv(f'{data_dir}/X_train.csv')
    X_test  = pd.read_csv(f'{data_dir}/X_test.csv')
    y_train = pd.read_csv(f'{data_dir}/y_train.csv').squeeze()
    y_test  = pd.read_csv(f'{data_dir}/y_test.csv').squeeze()
    logger.info(f"X_train: {X_train.shape}, X_test: {X_test.shape}")
    return X_train, X_test, y_train, y_test


# ─────────────────────────────────────────────
# Artefak helper functions
# ─────────────────────────────────────────────

def save_confusion_matrix_plot(y_test, y_pred, run_name: str) -> str:
    """Menyimpan plot confusion matrix sebagai artefak."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Tidak Sakit', 'Sakit Jantung'],
                yticklabels=['Tidak Sakit', 'Sakit Jantung'])
    ax.set_title(f'Confusion Matrix – {run_name}', fontsize=13, fontweight='bold')
    ax.set_ylabel('Aktual')
    ax.set_xlabel('Prediksi')
    path = f'confusion_matrix_{run_name.replace(" ", "_")}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def save_roc_curve_plot(y_test, y_prob, run_name: str) -> str:
    """Menyimpan plot ROC curve sebagai artefak."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC (AUC = {auc_val:.3f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC Curve – {run_name}', fontsize=13, fontweight='bold')
    ax.legend(loc='lower right')
    path = f'roc_curve_{run_name.replace(" ", "_")}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def save_feature_importance_plot(model, feature_names: list, run_name: str) -> str:
    """Menyimpan plot feature importance sebagai artefak."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(indices)), importances[indices], color='#3498db', alpha=0.8)
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel('Importance Score')
    ax.set_title(f'Top 15 Feature Importances – {run_name}', fontsize=13, fontweight='bold')
    path = f'feature_importance_{run_name.replace(" ", "_")}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def save_classification_report_json(y_test, y_pred, run_name: str) -> str:
    """Menyimpan classification report sebagai JSON artefak."""
    report = classification_report(y_test, y_pred,
                                    target_names=['Tidak Sakit', 'Sakit Jantung'],
                                    output_dict=True)
    path = f'classification_report_{run_name.replace(" ", "_")}.json'
    with open(path, 'w') as f:
        json.dump(report, f, indent=4)
    return path


def save_model_summary(params: dict, metrics: dict, run_name: str) -> str:
    """Menyimpan ringkasan model sebagai artefak teks."""
    path = f'model_summary_{run_name.replace(" ", "_")}.txt'
    with open(path, 'w') as f:
        f.write(f"Model Summary: {run_name}\n")
        f.write("=" * 50 + "\n\n")
        f.write("Parameters:\n")
        for k, v in params.items():
            f.write(f"  {k}: {v}\n")
        f.write("\nMetrics:\n")
        for k, v in metrics.items():
            f.write(f"  {k}: {v:.4f}\n")
    return path


# ─────────────────────────────────────────────
# Tuning Functions
# ─────────────────────────────────────────────

def train_rf_with_tuning(X_train, X_test, y_train, y_test):
    """Random Forest + GridSearchCV dengan manual logging."""
    logger.info("Hyperparameter tuning – Random Forest...")

    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [5, 10, None],
        'min_samples_split': [2, 5],
        'min_samples_leaf': [1, 2]
    }

    base_model = RandomForestClassifier(random_state=42, n_jobs=-1)
    grid_search = GridSearchCV(base_model, param_grid, cv=5,
                               scoring='f1', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    # CV score
    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='f1')

    params = grid_search.best_params_
    params['cv_folds'] = 5

    metrics = {
        'test_accuracy' : accuracy_score(y_test, y_pred),
        'test_precision': precision_score(y_test, y_pred),
        'test_recall'   : recall_score(y_test, y_pred),
        'test_f1'       : f1_score(y_test, y_pred),
        'test_roc_auc'  : roc_auc_score(y_test, y_prob),
        'cv_f1_mean'    : cv_scores.mean(),
        'cv_f1_std'     : cv_scores.std()
    }

    run_name = "RandomForest_Tuned"

    with mlflow.start_run(run_name=run_name):
        # Manual logging – params
        mlflow.log_params(params)

        # Manual logging – metrics
        mlflow.log_metrics(metrics)

        # Tags
        mlflow.set_tag("model_type",   "RandomForestClassifier")
        mlflow.set_tag("tuning",       "GridSearchCV")
        mlflow.set_tag("dataset",      "heart_disease_uci")
        mlflow.set_tag("stage",        "tuned")

        # Log model
        mlflow.sklearn.log_model(best_model, "random_forest_model",
                                  registered_model_name="HeartDiseaseRF")

        # ── Artefak tambahan ──────────────────────
        # 1. Confusion Matrix plot
        cm_path = save_confusion_matrix_plot(y_test, y_pred, run_name)
        mlflow.log_artifact(cm_path, "plots")

        # 2. ROC Curve plot
        roc_path = save_roc_curve_plot(y_test, y_prob, run_name)
        mlflow.log_artifact(roc_path, "plots")

        # 3. Feature Importance plot
        fi_path = save_feature_importance_plot(best_model,
                                               list(X_train.columns), run_name)
        mlflow.log_artifact(fi_path, "plots")

        # 4. Classification Report JSON
        cr_path = save_classification_report_json(y_test, y_pred, run_name)
        mlflow.log_artifact(cr_path, "reports")

        # 5. Model Summary text
        ms_path = save_model_summary(params, metrics, run_name)
        mlflow.log_artifact(ms_path, "reports")

        run_id = mlflow.active_run().info.run_id
        logger.info(f"RF Tuned Run ID  : {run_id}")
        logger.info(f"Best params      : {params}")
        logger.info(f"Test Accuracy    : {metrics['test_accuracy']:.4f}")
        logger.info(f"Test F1          : {metrics['test_f1']:.4f}")

    return best_model


def train_gbt_with_tuning(X_train, X_test, y_train, y_test):
    """Gradient Boosting + GridSearchCV dengan manual logging."""
    logger.info("Hyperparameter tuning – Gradient Boosting...")

    param_grid = {
        'n_estimators' : [100, 200],
        'learning_rate': [0.05, 0.1],
        'max_depth'    : [3, 5],
        'subsample'    : [0.8, 1.0]
    }

    base_model = GradientBoostingClassifier(random_state=42)
    grid_search = GridSearchCV(base_model, param_grid, cv=5,
                               scoring='f1', n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]

    cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring='f1')

    params = grid_search.best_params_
    params['cv_folds'] = 5

    metrics = {
        'test_accuracy' : accuracy_score(y_test, y_pred),
        'test_precision': precision_score(y_test, y_pred),
        'test_recall'   : recall_score(y_test, y_pred),
        'test_f1'       : f1_score(y_test, y_pred),
        'test_roc_auc'  : roc_auc_score(y_test, y_prob),
        'cv_f1_mean'    : cv_scores.mean(),
        'cv_f1_std'     : cv_scores.std()
    }

    run_name = "GradientBoosting_Tuned"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        mlflow.set_tag("model_type",   "GradientBoostingClassifier")
        mlflow.set_tag("tuning",       "GridSearchCV")
        mlflow.set_tag("dataset",      "heart_disease_uci")
        mlflow.set_tag("stage",        "tuned")

        mlflow.sklearn.log_model(best_model, "gradient_boosting_model",
                                  registered_model_name="HeartDiseaseGBT")

        cm_path  = save_confusion_matrix_plot(y_test, y_pred, run_name)
        roc_path = save_roc_curve_plot(y_test, y_prob, run_name)
        fi_path  = save_feature_importance_plot(best_model,
                                                list(X_train.columns), run_name)
        cr_path  = save_classification_report_json(y_test, y_pred, run_name)
        ms_path  = save_model_summary(params, metrics, run_name)

        for path, folder in [(cm_path,  "plots"),
                              (roc_path, "plots"),
                              (fi_path,  "plots"),
                              (cr_path,  "reports"),
                              (ms_path,  "reports")]:
            mlflow.log_artifact(path, folder)

        run_id = mlflow.active_run().info.run_id
        logger.info(f"GBT Tuned Run ID : {run_id}")
        logger.info(f"Best params      : {params}")
        logger.info(f"Test Accuracy    : {metrics['test_accuracy']:.4f}")
        logger.info(f"Test F1          : {metrics['test_f1']:.4f}")

    return best_model


def main():
    logger.info("=" * 60)
    logger.info("MODELLING TUNING – HEART DISEASE PREDICTION (ADVANCED)")
    logger.info("=" * 60)

    # ── Inisialisasi DagsHub (Advanced) ──────────────────────────
    # Ganti dengan repo owner dan nama repo Anda di DagsHub
    dagshub.init(
        repo_owner='ANDI-BACHDAR-DD',   # ganti dengan username DagsHub Anda
        repo_name='Workflow-CI',   # ganti dengan nama repo DagsHub Anda
        mlflow=True
    )
    # DagsHub akan otomatis set MLFLOW_TRACKING_URI
    mlflow.set_experiment("Heart_Disease_Prediction_Tuned")

    # Load data
    X_train, X_test, y_train, y_test = load_preprocessed_data()

    # Train dengan tuning
    rf_model  = train_rf_with_tuning(X_train, X_test, y_train, y_test)
    gbt_model = train_gbt_with_tuning(X_train, X_test, y_train, y_test)

    # Final comparison
    logger.info("\n" + "=" * 40)
    logger.info("PERBANDINGAN MODEL TUNED")
    logger.info("=" * 40)
    for name, model in [("Random Forest Tuned", rf_model),
                         ("Gradient Boosting Tuned", gbt_model)]:
        y_pred = model.predict(X_test)
        logger.info(f"\n{name}:")
        logger.info(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"  F1-Score : {f1_score(y_test, y_pred):.4f}")
        logger.info(f"  ROC-AUC  : {roc_auc_score(y_test, model.predict_proba(X_test)[:,1]):.4f}")

    logger.info("\nPelatihan selesai! Cek DagsHub / MLflow UI untuk artefak.")


if __name__ == '__main__':
    main()
