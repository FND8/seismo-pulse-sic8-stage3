# SeismoPulse Dashboard (Compact)

Versi ringkas dashboard **SeismoPulse** yang menyatukan seluruh logika dashboard (MQTT, inferensi ML, koleksi data, simulasi, dan Asisten Analisis AI Gemini) ke dalam satu file [`dashboard.py`](dashboard.py).

## Menjalankan Secara Lokal

1. Buat virtual environment & pasang dependensi:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```
2. Salin `.env.example` menjadi `.env`, lalu isi `GEMINI_API_KEY` dan `MQTT_TOPIC_PREFIX`:
   ```env
   GEMINI_API_KEY="api-key-gemini-anda"
   MQTT_TOPIC_PREFIX="sic8/samsul/predictive"
   ```
3. Jalankan dashboard:
   ```powershell
   .\.venv\Scripts\streamlit.exe run dashboard.py
   ```

## Struktur repositori

| Path | Isi |
|---|---|
| `firmware/SeismoPulse/SeismoPulse.ino` | Firmware ESP32 yang di-upload saat pengambilan data (MPU6050, DHT11, LCD I2C, LED, buzzer, tombol, MQTT). Motor tersambung langsung ke baterai. |
| `logger_koleksi.py` | Merekam telemetry MQTT menjadi `data/koleksi_<sesi>.csv` berlabel. |
| `data/koleksi_H01.csv` ... `koleksi_M06.csv` | Dataset asli: 18 sesi (6 HEALTHY, 6 WATCH, 6 MAINTENANCE), 540 baris, direkam 14 Desember 2026. |
| `notebooks/SeismoPulse_v6_AI.ipynb` | Cleaning, training (Decision Tree dan Random Forest), evaluasi, dan ekspor model. |
| `ml/model.joblib` | Model Random Forest yang dipakai dashboard. |
| `ml/results/` | Keluaran notebook: confusion matrix, feature importance, boxplot fitur, perbandingan model, ringkasan outlier, distribusi data. |
| `dashboard.py` | Dashboard Streamlit: inference, kirim status ke ESP32, grafik, asisten AI Gemini. |

## Firmware ESP32

1. Buka `firmware/SeismoPulse/SeismoPulse.ino` di Arduino IDE (core ESP32 4.0.0).
2. Pasang library PubSubClient, ArduinoJson v7, DHT sensor library (Adafruit), dan LiquidCrystal_I2C.
3. Isi `WIFI_SSID` dan `WIFI_PASS` sebelum upload. Jangan commit nilai aslinya.
4. Serial monitor 115200. Ketik `S <session_id>` untuk mengganti ID sesi.

## Merekam dataset

```powershell
.\.venv\Scripts\python.exe logger_koleksi.py
```

## Training ulang model

Jalankan `notebooks/SeismoPulse_v6_AI.ipynb` (Google Colab atau lokal) dengan 18 file `koleksi_*.csv` di folder kerja notebook. Hasil disimpan di `outputs/`. Salin `outputs/model.joblib` ke `ml/model.joblib`.

## Keamanan

API key Gemini dan password WiFi tidak disimpan di repositori. Isi lewat `.env` atau `.streamlit/secrets.toml` di laptop masing-masing. Broker MQTT yang dipakai adalah broker publik tanpa login.
