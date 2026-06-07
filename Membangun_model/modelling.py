"""
modelling.py
Pelatihan model machine learning menggunakan MLflow Tracking UI.
Menggunakan autolog dari MLflow untuk logging otomatis.

Jalankan dengan:
    python modelling.py
"""

import os
import pickle
import logging
import pandas as pd
import numpy as np

import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report)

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


def train_random_forest(X_train, X_test, y_train, y_test):
    """Melatih Random Forest dengan MLflow autolog."""
    logger.info("Melatih model Random Forest...")
    
    # Aktifkan autolog MLflow untuk sklearn
    mlflow.sklearn.autolog()
    
    with mlflow.start_run(run_name="RandomForest_Baseline"):
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        # Autolog sudah menangkap parameter dan metrik utama
        # Tambahkan beberapa metrik tambahan
        mlflow.log_metric("test_accuracy",  accuracy_score(y_test, y_pred))
        mlflow.log_metric("test_precision", precision_score(y_test, y_pred))
        mlflow.log_metric("test_recall",    recall_score(y_test, y_pred))
        mlflow.log_metric("test_f1",        f1_score(y_test, y_pred))
        mlflow.log_metric("test_roc_auc",
                          roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
        
        # Log tag
        mlflow.set_tag("model_type", "RandomForestClassifier")
        mlflow.set_tag("dataset", "heart_disease_uci")
        mlflow.set_tag("stage", "baseline")
        
        run_id = mlflow.active_run().info.run_id
        logger.info(f"Random Forest Run ID: {run_id}")
        logger.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
        
        return model, run_id


def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Melatih Logistic Regression dengan MLflow autolog."""
    logger.info("Melatih model Logistic Regression...")
    
    mlflow.sklearn.autolog()
    
    with mlflow.start_run(run_name="LogisticRegression_Baseline"):
        model = LogisticRegression(
            C=1.0,
            max_iter=1000,
            solver='lbfgs',
            random_state=42
        )
        
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        mlflow.log_metric("test_accuracy",  accuracy_score(y_test, y_pred))
        mlflow.log_metric("test_precision", precision_score(y_test, y_pred))
        mlflow.log_metric("test_recall",    recall_score(y_test, y_pred))
        mlflow.log_metric("test_f1",        f1_score(y_test, y_pred))
        mlflow.log_metric("test_roc_auc",
                          roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
        
        mlflow.set_tag("model_type", "LogisticRegression")
        mlflow.set_tag("dataset", "heart_disease_uci")
        mlflow.set_tag("stage", "baseline")
        
        run_id = mlflow.active_run().info.run_id
        logger.info(f"Logistic Regression Run ID: {run_id}")
        logger.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
        
        return model, run_id


def main():
    logger.info("=" * 60)
    logger.info("MEMULAI PELATIHAN MODEL - HEART DISEASE PREDICTION")
    logger.info("=" * 60)
    
    # Set MLflow tracking URI ke lokal
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("Heart_Disease_Prediction")
    
    # Load data
    X_train, X_test, y_train, y_test = load_preprocessed_data()
    
    # Train models
    rf_model,  rf_run_id  = train_random_forest(X_train, X_test, y_train, y_test)
    lr_model,  lr_run_id  = train_logistic_regression(X_train, X_test, y_train, y_test)
    
    # Evaluasi final
    logger.info("\n" + "=" * 40)
    logger.info("RINGKASAN HASIL PELATIHAN")
    logger.info("=" * 40)
    
    for name, model in [("Random Forest", rf_model), ("Logistic Regression", lr_model)]:
        y_pred = model.predict(X_test)
        logger.info(f"\n{name}:")
        logger.info(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
        logger.info(f"  Precision: {precision_score(y_test, y_pred):.4f}")
        logger.info(f"  Recall   : {recall_score(y_test, y_pred):.4f}")
        logger.info(f"  F1-Score : {f1_score(y_test, y_pred):.4f}")
    
    logger.info("\nPelatihan selesai! Cek MLflow UI di http://127.0.0.1:5000")
    logger.info("Jalankan: mlflow ui --host 127.0.0.1 --port 5000")


if __name__ == '__main__':
    main()
