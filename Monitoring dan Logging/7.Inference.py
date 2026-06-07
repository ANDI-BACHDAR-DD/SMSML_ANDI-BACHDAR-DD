"""
7.Inference.py
Script inference untuk model Heart Disease Prediction.
Dapat digunakan untuk menguji model yang sudah di-serve.

Cara serving model:
    mlflow models serve -m "models:/HeartDiseaseRF/1" --host 127.0.0.1 --port 5002 --no-conda

Cara menjalankan inference:
    python 7.Inference.py
"""

import json
import logging
import requests
import numpy as np
import pandas as pd
import pickle
import os

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ─── Konfigurasi serving endpoint ───────────────────────────
MODEL_SERVING_URL = "http://127.0.0.1:5002/invocations"
FEATURE_COLUMNS_PATH = "heart_disease_preprocessing/feature_columns.pkl"


def load_feature_columns():
    """Memuat daftar fitur yang digunakan saat training."""
    if os.path.exists(FEATURE_COLUMNS_PATH):
        with open(FEATURE_COLUMNS_PATH, 'rb') as f:
            return pickle.load(f)
    # Fallback: definisi manual
    return [
        'age', 'sex', 'trestbps', 'chol', 'fbs', 'thalach',
        'exang', 'oldpeak', 'ca',
        'cp_0', 'cp_1', 'cp_2', 'cp_3',
        'restecg_0', 'restecg_1', 'restecg_2',
        'slope_0', 'slope_1', 'slope_2',
        'thal_0', 'thal_1', 'thal_2', 'thal_3'
    ]


def preprocess_input(raw_data: dict, feature_columns: list) -> pd.DataFrame:
    """
    Melakukan preprocessing input mentah agar sesuai format model.
    
    Args:
        raw_data: Dictionary fitur asli dari pengguna
        feature_columns: Daftar kolom yang diharapkan model
    Returns:
        DataFrame yang siap dikirim ke model
    """
    # One-Hot Encoding untuk fitur kategorikal
    ohe_features = {
        'cp'      : [0, 1, 2, 3],
        'restecg' : [0, 1, 2],
        'slope'   : [0, 1, 2],
        'thal'    : [0, 1, 2, 3]
    }
    
    processed = raw_data.copy()
    
    for feat, categories in ohe_features.items():
        if feat in processed:
            val = processed.pop(feat)
            for cat in categories:
                processed[f'{feat}_{cat}'] = int(val == cat)
    
    # Buat DataFrame dengan kolom sesuai model
    df = pd.DataFrame([processed])
    
    # Pastikan semua kolom ada (isi 0 jika tidak ada)
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
    
    # Urutan kolom sesuai training
    df = df[feature_columns]
    return df


def predict_single(sample: dict, feature_columns: list) -> dict:
    """
    Melakukan prediksi untuk satu sampel data.
    
    Args:
        sample: Dictionary berisi fitur pasien
        feature_columns: Kolom fitur model
    Returns:
        Dictionary berisi hasil prediksi
    """
    df = preprocess_input(sample, feature_columns)
    
    payload = {
        "dataframe_split": {
            "columns": df.columns.tolist(),
            "data": df.values.tolist()
        }
    }
    
    try:
        response = requests.post(
            MODEL_SERVING_URL,
            headers={"Content-Type": "application/json"},
            data=json.dumps(payload),
            timeout=10
        )
        response.raise_for_status()
        result = response.json()
        
        prediction = result.get('predictions', [None])[0]
        label = "Sakit Jantung ❤️" if prediction == 1 else "Tidak Sakit ✅"
        
        return {
            'prediction'   : int(prediction),
            'label'        : label,
            'status'       : 'success',
            'input_features': sample
        }
        
    except requests.exceptions.ConnectionError:
        logger.error("Tidak bisa terhubung ke model server!")
        logger.info(f"Pastikan model sudah di-serve di: {MODEL_SERVING_URL}")
        return {
            'prediction': None,
            'label'     : 'Error: Server tidak tersedia',
            'status'    : 'connection_error'
        }
    except Exception as e:
        logger.error(f"Error saat inference: {e}")
        return {
            'prediction': None,
            'label'     : f'Error: {str(e)}',
            'status'    : 'error'
        }


def predict_batch(samples: list, feature_columns: list) -> list:
    """
    Melakukan prediksi batch.
    
    Args:
        samples: List dictionary berisi fitur pasien
        feature_columns: Kolom fitur model
    Returns:
        List hasil prediksi
    """
    results = []
    for i, sample in enumerate(samples):
        logger.info(f"Prediksi sampel {i+1}/{len(samples)}...")
        result = predict_single(sample, feature_columns)
        results.append(result)
    return results


def main():
    logger.info("=" * 60)
    logger.info("INFERENCE SCRIPT – HEART DISEASE PREDICTION")
    logger.info("=" * 60)
    logger.info(f"Model Endpoint: {MODEL_SERVING_URL}")

    feature_columns = load_feature_columns()
    logger.info(f"Jumlah fitur: {len(feature_columns)}")

    # ── Contoh data pasien ────────────────────────────────────
    test_samples = [
        {
            # Pasien 1: berisiko tinggi
            'age': 63, 'sex': 1, 'cp': 3, 'trestbps': 145,
            'chol': 233, 'fbs': 1, 'restecg': 0, 'thalach': 150,
            'exang': 0, 'oldpeak': 2.3, 'slope': 0, 'ca': 0, 'thal': 1
        },
        {
            # Pasien 2: berisiko rendah
            'age': 37, 'sex': 1, 'cp': 2, 'trestbps': 130,
            'chol': 250, 'fbs': 0, 'restecg': 1, 'thalach': 187,
            'exang': 0, 'oldpeak': 3.5, 'slope': 0, 'ca': 0, 'thal': 2
        },
        {
            # Pasien 3: wanita paruh baya
            'age': 55, 'sex': 0, 'cp': 0, 'trestbps': 132,
            'chol': 342, 'fbs': 0, 'restecg': 1, 'thalach': 166,
            'exang': 0, 'oldpeak': 1.2, 'slope': 2, 'ca': 0, 'thal': 2
        }
    ]

    logger.info("\n" + "=" * 40)
    logger.info("HASIL PREDIKSI")
    logger.info("=" * 40)

    results = predict_batch(test_samples, feature_columns)

    for i, (sample, result) in enumerate(zip(test_samples, results)):
        logger.info(f"\nPasien {i+1}:")
        logger.info(f"  Usia   : {sample['age']} tahun")
        logger.info(f"  Hasil  : {result['label']}")
        logger.info(f"  Status : {result['status']}")

    logger.info("\nInference selesai!")
    logger.info("Pastikan model server berjalan sebelum menjalankan script ini.")
    logger.info(f"Perintah serving: mlflow models serve -m 'models:/HeartDiseaseRF/1' "
                f"--host 127.0.0.1 --port 5002 --no-conda")


if __name__ == '__main__':
    main()
