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
