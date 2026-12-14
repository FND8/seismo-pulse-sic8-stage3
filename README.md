# SeismoPulse

Deteksi dini ketidakseimbangan pada motor DC berbaling-baling. ESP32 membaca getaran dengan MPU6050, laptop memprediksi kondisinya dengan Random Forest, lalu status dikirim balik ke ESP32.

```
MPU6050 -> ESP32 (12 fitur) -> MQTT -> dashboard.py (model) -> MQTT -> ESP32 (LED, buzzer, LCD)
```

| Status | Kondisi | Respons alat |
|---|---|---|
| HEALTHY | Baling-baling tanpa beban | LED hijau |
| WATCH | 1 koin kecil di ujung bilah | LED merah berkedip |
| MAINTENANCE | 1 koin kecil + 1 koin sedang di ujung bilah | LED merah, buzzer, status terkunci |

## Menjalankan dashboard

Butuh Python 3.12 atau lebih baru. Perintah untuk Windows PowerShell, dijalankan dari folder repo.

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\pip install -r requirements.txt
```

```powershell
Copy-Item .env.example .env
```

Buka `.env`, isi `GEMINI_API_KEY` (hanya untuk asisten AI; prediksi dan alarm berjalan tanpa key).

```powershell
.\.venv\Scripts\streamlit run dashboard.py
```

Tanpa alat, aktifkan **Mode simulasi** di sidebar. Dashboard memutar ulang CSV di `data/`.

## Memasang alat

| Komponen | Pin ESP32 |
|---|---|
| MPU6050 dan LCD 16x2 I2C | SDA 21, SCL 22 |
| DHT11 | 14 |
| Tombol | 13 ke GND |
| Buzzer aktif | 33 |
| LED hijau / merah (resistor 220 ohm) | 16 / 4 |

Sensor memakai 3V3, LCD memakai VIN (5 V), ESP32 diberi daya lewat USB. Motor tersambung **langsung** ke baterai 2x18650 lewat sakelar, jadi ESP32 tidak bisa mematikannya.

1. Buka `firmware/SeismoPulse/SeismoPulse.ino` di Arduino IDE (core ESP32 4.0.0).
2. Pasang library PubSubClient, ArduinoJson v7, DHT sensor library (Adafruit), dan LiquidCrystal I2C.
3. Isi `WIFI_SSID` dan `WIFI_PASS`, lalu upload. Jangan commit nilai aslinya.
4. Serial monitor memakai 115200 baud.

## Cara operasi

1. Nyalakan ESP32, jalankan dashboard, lalu nyalakan motor. Motor yang diam diprediksi MAINTENANCE karena kondisi itu tidak ada di data latih.
2. Saat MAINTENANCE: matikan sakelar baterai dan periksa bilah.
3. Tekan tombol sebentar (atau **ACK** di dashboard) untuk membisukan buzzer.
4. Tahan tombol 2 detik (atau **RESTART** di dashboard) untuk membuka kunci, lalu nyalakan motor dalam 10 detik.

## Data dan model

Merekam ulang dataset (tutup dashboard dulu):

```powershell
.\.venv\Scripts\python logger_koleksi.py
```

Training ulang: jalankan `notebooks/SeismoPulse_v6_AI.ipynb` di Google Colab dan unggah ke-18 file `data/koleksi_*.csv`. Salin `outputs/model.joblib` ke `ml/model.joblib`.

Dataset: 18 sesi, 540 baris mentah, 486 setelah cleaning, direkam 14 Desember 2026. Sesi H06, W06, dan M06 dipakai sebagai data uji.

| Random Forest | Akurasi | Macro F1 |
|---|---|---|
| Cross-validation (15 sesi) | 0,941 | 0,940 (simpangan 0,102) |
| Data uji (81 baris) | 1,000 | 1,000 |

Data uji hanya satu sesi per kelas dan direkam di hari yang sama, jadi angka 1,000 belum menunjukkan performa di kondisi lain.

## Isi repo

| Path | Isi |
|---|---|
| `dashboard.py` | Inference, dashboard Streamlit, asisten AI |
| `logger_koleksi.py` | Perekam dataset dari MQTT |
| `firmware/` | Program ESP32 |
| `data/` | Dataset per sesi |
| `notebooks/` | Cleaning, training, evaluasi |
| `ml/` | Model dan hasil evaluasi |

## Keamanan

MQTT memakai broker publik `broker.hivemq.com` tanpa login, sehingga siapa pun yang tahu nama topik bisa membaca data dan mengirim perintah. Matikan alat jika tidak dipakai. API key dan password WiFi tidak boleh di-commit.
