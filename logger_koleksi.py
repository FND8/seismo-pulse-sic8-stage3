"""Rekam telemetry ESP32 ke CSV berlabel, satu file per sesi.

Pemakaian:   python logger_koleksi.py
Muncul daftar 18 sesi; pilih sesi yang mau direkam (atau direkam ulang).
Hasil: data/koleksi_H01.csv, data/koleksi_W01.csv, dst.
Tidak perlu mengetik S H01 di Serial Monitor: label ditentukan oleh script ini.

Script ini hanya mendengarkan, tidak pernah mengirim command ke ESP32.
Butuh:  pip install paho-mqtt
"""
import argparse
import csv
import json
import queue
import time
from datetime import datetime, timezone
from pathlib import Path

# HARUS SAMA dengan firmware SeismoPulse.ino
MQTT_HOST = "broker.hivemq.com"
MQTT_PORT = 1883
PREFIX = "sic8/samsul/predictive"
TOPIC_TELEMETRY = f"{PREFIX}/telemetry"
TOPIC_COMMAND = f"{PREFIX}/command"

FEATURES = [f"{f}_{a}" for a in "xyz" for f in ("rms", "p2p", "kurt", "crest")]
COLUMNS = ["timestamp", "received_at", "session_id", "pwm", *FEATURES,
           "temp", "hum", "label"]
DATA_DIR = Path(__file__).resolve().parent / "data"

# Urutan selang-seling: H01, W01, M01, H02, ...
SESSIONS = [f"{kelas}0{nomor}" for nomor in range(1, 7) for kelas in "HWM"]
LABELS = {"H": "HEALTHY", "W": "WATCH", "M": "MAINTENANCE"}
BEBAN = {"H": "TANPA koin", "W": "1 koin kecil di ujung bilah", "M": "1 koin kecil + 1 koin sedang di ujung bilah"}

ROWS_PER_SESSION = 30     # sekitar 1 menit; notebook membuang 5 detik pertama
MIN_RMS = 0.015           # di bawah ini motor dianggap tidak berputar (motor mati ~0.003 g)


def session_path(session_id, data_dir=DATA_DIR):
    return Path(data_dir) / f"koleksi_{session_id}.csv"


def row_count(session_id, data_dir=DATA_DIR):
    path = session_path(session_id, data_dir)
    if not path.exists():
        return 0
    with path.open(newline="", encoding="utf-8") as fh:
        return sum(1 for _ in csv.DictReader(fh))


def parse(message):
    """Ubah pesan MQTT jadi dict. None bila tidak lengkap."""
    try:
        data = json.loads(message)
        values = [float(data[name]) for name in FEATURES]
        float(data["timestamp"])
    except (ValueError, KeyError, TypeError):
        return None
    data.update(zip(FEATURES, values))
    return data


def record(session_id, inbox, target, min_rms):
    """Kumpulkan `target` baris untuk satu sesi. Belum ditulis ke file."""
    while not inbox.empty():                 # buang data lama sebelum Enter ditekan
        inbox.get_nowait()
    rows, idle_count = [], 0
    while len(rows) < target:
        try:
            data = parse(inbox.get(timeout=10))
        except queue.Empty:
            print("  [TUNGGU] 10 detik tanpa data. Cek ESP32 dan WiFi-nya.")
            continue
        if data is None:
            continue
        rms = max(data["rms_x"], data["rms_y"], data["rms_z"])
        if rms < min_rms:
            idle_count += 1
            print(f"  [LEWAT] getaran {rms:.3f} g, motor berputar? ({idle_count})")
            continue
        data["session_id"] = session_id
        data["label"] = LABELS[session_id[0]]
        data["received_at"] = datetime.now(timezone.utc).isoformat()
        rows.append(data)
        print(f"  {len(rows):2d}/{target}  rms x={data['rms_x']:.3f} "
              f"y={data['rms_y']:.3f} z={data['rms_z']:.3f}")
    return rows


def save(session_id, rows, data_dir=DATA_DIR):
    """Tulis file sesi. Rekaman lama (bila ada) disimpan sebagai .bak, tidak dibaca notebook."""
    path = session_path(session_id, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            if path.exists():
                path.replace(path.with_name(path.name + ".bak"))
            with path.open("w", newline="", encoding="utf-8") as fh:
                writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
            return path
        except PermissionError:
            input(f"  Tutup {path.name} di Excel, lalu tekan Enter...")


def choose_session():
    """Tampilkan status 18 sesi, kembalikan pilihan pengguna (None = keluar)."""
    counts = {sid: row_count(sid) for sid in SESSIONS}
    print("\nSesi yang sudah direkam (angka = jumlah baris, - = belum):")
    for nomor in range(1, 7):
        print("   " + "".join(f"{k}0{nomor}: {counts[f'{k}0{nomor}'] or '-':<8}" for k in "HWM"))
    nxt = next((sid for sid in SESSIONS if not counts[sid]), None)
    hint = f"Enter = {nxt}, " if nxt else ""
    while True:
        choice = input(f"Rekam sesi apa? ({hint}q = keluar): ").strip().upper() or nxt
        if choice == "Q":
            return None
        if choice not in SESSIONS:
            print("  Tulis H01-H06, W01-W06, M01-M06, atau q.")
        elif not counts[choice] or input(f"  {choice} sudah ada. Rekam ulang? (y/t): ").strip().lower() == "y":
            return choice


def main():
    ap = argparse.ArgumentParser(description="Rekam sesi koleksi SeismoPulse.")
    ap.add_argument("--baris", type=int, default=ROWS_PER_SESSION, help="baris per sesi")
    ap.add_argument("--min-rms", type=float, default=MIN_RMS, help="batas motor berputar (g)")
    args = ap.parse_args()

    import paho.mqtt.client as mqtt

    inbox = queue.Queue()

    def on_connect(client, userdata, flags, reason_code, properties):
        client.subscribe([(TOPIC_TELEMETRY, 0), (TOPIC_COMMAND, 0)])

    def on_message(client, userdata, msg):
        if msg.topic == TOPIC_TELEMETRY:
            inbox.put(msg.payload)
        else:
            print("  [PERINGATAN] ada command ke ESP32. Matikan semua dashboard.")

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=30)
    client.loop_start()
    try:
        while (sid := choose_session()) is not None:
            input(f"\n{sid} {LABELS[sid[0]]}: pasang {BEBAN[sid[0]]}, "
                  "nyalakan motor, tunggu stabil, lalu tekan Enter...")
            try:
                rows = record(sid, inbox, args.baris, args.min_rms)
            except KeyboardInterrupt:
                print(f"\n{sid} dibatalkan, tidak disimpan.")
                continue
            path = save(sid, rows)
            rata = " ".join(f"{a}={sum(r['rms_' + a] for r in rows) / len(rows):.3f}" for a in "xyz")
            print(f"  Tersimpan di {path.name}. Rata-rata rms {rata}. Matikan motor.")
    except (KeyboardInterrupt, EOFError):
        print("\nKeluar.")
    finally:
        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
