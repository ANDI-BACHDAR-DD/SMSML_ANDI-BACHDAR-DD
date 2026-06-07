"""
prometheus_exporter.py
Prometheus exporter untuk monitoring performa sistem machine learning.
Menyediakan > 10 metriks untuk memenuhi Kriteria 4 Advanced.

Jalankan: python prometheus_exporter.py
Endpoint: http://localhost:8000/metrics
"""

import time
import os
import json
import logging
import threading
import random
import pickle
import numpy as np
import pandas as pd
import psutil

from http.server import HTTPServer, BaseHTTPRequestHandler
from prometheus_client import (
    Counter, Gauge, Histogram, Summary,
    generate_latest, CONTENT_TYPE_LATEST,
    CollectorRegistry, REGISTRY
)
import mlflow

# ─────────────────────────────────────────────────────────────
# Konfigurasi logging
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────
# Definisi Metriks Prometheus (≥ 10 metriks)
# ─────────────────────────────────────────────────────────────

# 1. Jumlah total request prediksi
PREDICTION_REQUESTS_TOTAL = Counter(
    'heart_disease_prediction_requests_total',
    'Total jumlah request prediksi yang diterima',
    ['model_name', 'status']
)

# 2. Latensi prediksi (histogram)
PREDICTION_LATENCY_SECONDS = Histogram(
    'heart_disease_prediction_latency_seconds',
    'Latensi prediksi model (dalam detik)',
    ['model_name'],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0]
)

# 3. Akurasi model (gauge – diperbarui per batch)
MODEL_ACCURACY = Gauge(
    'heart_disease_model_accuracy',
    'Akurasi model pada batch terbaru',
    ['model_name']
)

# 4. Precision model
MODEL_PRECISION = Gauge(
    'heart_disease_model_precision',
    'Precision model pada batch terbaru',
    ['model_name']
)

# 5. Recall model
MODEL_RECALL = Gauge(
    'heart_disease_model_recall',
    'Recall model pada batch terbaru',
    ['model_name']
)

# 6. F1-Score model
MODEL_F1_SCORE = Gauge(
    'heart_disease_model_f1_score',
    'F1-Score model pada batch terbaru',
    ['model_name']
)

# 7. ROC-AUC model
MODEL_ROC_AUC = Gauge(
    'heart_disease_model_roc_auc',
    'ROC-AUC model pada batch terbaru',
    ['model_name']
)

# 8. Prediksi positif (sakit jantung) per batch
POSITIVE_PREDICTIONS = Gauge(
    'heart_disease_positive_predictions_count',
    'Jumlah prediksi positif (sakit jantung) pada batch terbaru',
    ['model_name']
)

# 9. Prediksi negatif (tidak sakit) per batch
NEGATIVE_PREDICTIONS = Gauge(
    'heart_disease_negative_predictions_count',
    'Jumlah prediksi negatif (tidak sakit) pada batch terbaru',
    ['model_name']
)

# 10. Drift skor fitur (simulasi data drift detection)
FEATURE_DRIFT_SCORE = Gauge(
    'heart_disease_feature_drift_score',
    'Skor drift distribusi fitur input (0=tidak ada drift, 1=drift penuh)',
    ['feature_name']
)

# 11. Penggunaan CPU
CPU_USAGE_PERCENT = Gauge(
    'heart_disease_cpu_usage_percent',
    'Persentase penggunaan CPU saat melayani model'
)

# 12. Penggunaan RAM
MEMORY_USAGE_BYTES = Gauge(
    'heart_disease_memory_usage_bytes',
    'Penggunaan memori proses dalam bytes'
)

# 13. Jumlah request error
PREDICTION_ERRORS_TOTAL = Counter(
    'heart_disease_prediction_errors_total',
    'Total jumlah error saat prediksi',
    ['error_type']
)

# 14. Throughput (request per detik)
REQUEST_THROUGHPUT = Gauge(
    'heart_disease_request_throughput_per_second',
    'Jumlah request yang diproses per detik'
)

# 15. Confidence score rata-rata prediksi
AVG_CONFIDENCE_SCORE = Gauge(
    'heart_disease_avg_confidence_score',
    'Rata-rata confidence score (probabilitas) prediksi model',
    ['model_name']
)


# ─────────────────────────────────────────────────────────────
# Kelas Simulasi Inference untuk menghasilkan metriks
# ─────────────────────────────────────────────────────────────

class ModelMonitor:
    """Simulasi monitoring model ML yang berjalan di background."""

    def __init__(self, model_name: str = "RandomForest_HeartDisease"):
        self.model_name = model_name
        self.request_count = 0
        self.last_request_count = 0
        self.last_time = time.time()
        logger.info(f"ModelMonitor diinisialisasi untuk: {model_name}")

    def simulate_prediction(self):
        """Simulasi satu request prediksi."""
        start_time = time.time()
        
        try:
            # Simulasi latensi prediksi
            latency = random.uniform(0.005, 0.08)
            time.sleep(latency)
            
            # Simulasi hasil prediksi
            prediction = random.choice([0, 1])
            confidence = random.uniform(0.55, 0.98)
            
            # Update counter
            PREDICTION_REQUESTS_TOTAL.labels(
                model_name=self.model_name, status='success'
            ).inc()
            
            # Record latensi
            PREDICTION_LATENCY_SECONDS.labels(
                model_name=self.model_name
            ).observe(time.time() - start_time)
            
            self.request_count += 1
            return prediction, confidence
            
        except Exception as e:
            PREDICTION_REQUESTS_TOTAL.labels(
                model_name=self.model_name, status='error'
            ).inc()
            PREDICTION_ERRORS_TOTAL.labels(error_type=type(e).__name__).inc()
            raise

    def update_model_metrics(self):
        """Perbarui metriks performa model (simulasi batch evaluation)."""
        # Simulasi metriks model dengan sedikit noise
        base_accuracy  = 0.82
        base_precision = 0.80
        base_recall    = 0.84
        base_f1        = 0.82
        base_roc_auc   = 0.88

        noise = lambda: random.uniform(-0.03, 0.03)

        MODEL_ACCURACY.labels(model_name=self.model_name).set(base_accuracy  + noise())
        MODEL_PRECISION.labels(model_name=self.model_name).set(base_precision + noise())
        MODEL_RECALL.labels(model_name=self.model_name).set(base_recall    + noise())
        MODEL_F1_SCORE.labels(model_name=self.model_name).set(base_f1       + noise())
        MODEL_ROC_AUC.labels(model_name=self.model_name).set(base_roc_auc   + noise())

    def update_prediction_distribution(self, predictions: list, confidences: list):
        """Perbarui distribusi prediksi."""
        positives = sum(p == 1 for p in predictions)
        negatives = sum(p == 0 for p in predictions)
        avg_conf  = sum(confidences) / len(confidences) if confidences else 0

        POSITIVE_PREDICTIONS.labels(model_name=self.model_name).set(positives)
        NEGATIVE_PREDICTIONS.labels(model_name=self.model_name).set(negatives)
        AVG_CONFIDENCE_SCORE.labels(model_name=self.model_name).set(avg_conf)

    def update_drift_scores(self):
        """Simulasi deteksi data drift per fitur."""
        features = ['age', 'trestbps', 'chol', 'thalach',
                    'oldpeak', 'ca', 'sex', 'fbs', 'exang']
        for feat in features:
            # Simulasi drift score (semakin tinggi = lebih banyak drift)
            drift = random.uniform(0.0, 0.25)
            FEATURE_DRIFT_SCORE.labels(feature_name=feat).set(drift)

    def update_system_metrics(self):
        """Perbarui metriks sistem (CPU & RAM)."""
        CPU_USAGE_PERCENT.set(psutil.cpu_percent(interval=None))
        proc = psutil.Process(os.getpid())
        MEMORY_USAGE_BYTES.set(proc.memory_info().rss)

    def update_throughput(self):
        """Perbarui throughput (request/detik)."""
        now = time.time()
        elapsed = now - self.last_time
        if elapsed > 0:
            throughput = (self.request_count - self.last_request_count) / elapsed
            REQUEST_THROUGHPUT.set(throughput)
            self.last_request_count = self.request_count
            self.last_time = now

    def run_monitoring_loop(self, interval: float = 5.0):
        """Loop utama monitoring – dijalankan di thread terpisah."""
        logger.info(f"Monitoring loop dimulai (interval={interval}s)...")
        
        while True:
            try:
                # Simulasi batch prediksi
                batch_predictions = []
                batch_confidences = []
                for _ in range(random.randint(5, 20)):
                    pred, conf = self.simulate_prediction()
                    batch_predictions.append(pred)
                    batch_confidences.append(conf)

                # Perbarui semua metriks
                self.update_model_metrics()
                self.update_prediction_distribution(batch_predictions, batch_confidences)
                self.update_drift_scores()
                self.update_system_metrics()
                self.update_throughput()

                logger.debug(f"Metriks diperbarui – batch size: {len(batch_predictions)}")
                time.sleep(interval)

            except Exception as e:
                logger.error(f"Error dalam monitoring loop: {e}")
                time.sleep(interval)


# ─────────────────────────────────────────────────────────────
# HTTP Server untuk expose metriks ke Prometheus
# ─────────────────────────────────────────────────────────────

class MetricsHandler(BaseHTTPRequestHandler):
    """Handler HTTP untuk endpoint /metrics."""

    def do_GET(self):
        if self.path == '/metrics':
            output = generate_latest(REGISTRY)
            self.send_response(200)
            self.send_header('Content-Type', CONTENT_TYPE_LATEST)
            self.end_headers()
            self.wfile.write(output)
        elif self.path == '/health':
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status": "healthy"}')
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'Not Found')

    def log_message(self, format, *args):
        # Suppress default HTTP logs agar tidak berisik
        pass


def start_metrics_server(host: str = '0.0.0.0', port: int = 8000):
    """Jalankan HTTP server untuk expose Prometheus metrics."""
    server = HTTPServer((host, port), MetricsHandler)
    logger.info(f"Prometheus exporter berjalan di http://{host}:{port}/metrics")
    server.serve_forever()


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Prometheus Exporter – Heart Disease Model')
    parser.add_argument('--host',     type=str,  default='0.0.0.0')
    parser.add_argument('--port',     type=int,  default=8000)
    parser.add_argument('--interval', type=float, default=5.0,
                        help='Interval update metriks (detik)')
    args = parser.parse_args()

    # Inisialisasi monitor
    monitor = ModelMonitor(model_name="RandomForest_HeartDisease")

    # Jalankan monitoring loop di thread background
    monitor_thread = threading.Thread(
        target=monitor.run_monitoring_loop,
        kwargs={'interval': args.interval},
        daemon=True
    )
    monitor_thread.start()

    # Jalankan HTTP server (blocking)
    start_metrics_server(host=args.host, port=args.port)
