#pragma once
#include <Arduino.h>

// ============================================================
// SeismoPulse v4.0 (Stage 4) - Konfigurasi Global & Pin ESP32
// ============================================================

#if __has_include("secrets.h")
#include "secrets.h"
#else
#define WIFI_SSID "GANTI_SSID_WIFI"
#define WIFI_PASS "GANTI_PASSWORD_WIFI"
#endif

// ---------------- Broker MQTT Publik ----------------
#define MQTT_HOST       "broker.hivemq.com"
#define MQTT_PORT       1883
#define TOPIC_PREFIX    "sic8/samsul/predictive"
#define TOPIC_TELEMETRY TOPIC_PREFIX "/telemetry"
#define TOPIC_COMMAND   TOPIC_PREFIX "/command"
#define TOPIC_SERVICE   TOPIC_PREFIX "/service"

// ---------------- Pin ESP32 DevKit 38-Pin ----------------
#define PIN_SDA        21
#define PIN_SCL        22
#define PIN_DHT        14
#define PIN_BTN        13
#define PIN_BUZZER     33
#define PIN_LED_GREEN  16
#define PIN_LED_RED     4
#define PIN_RELAY      26   // Relay 1-Ch 5V Optocoupler (COM-NO fail-safe)

// Sesuaikan dengan modul relay dari Ilyas:
// true  = Active LOW  (LOW menutup NO / menyalakan motor)
// false = Active HIGH (HIGH menutup NO / menyalakan motor)
#define RELAY_ACTIVE_LOW true

// ---------------- Alamat I2C & Timeout ----------------
#define MPU_ADDR        0x68
#define LCD_ADDR        0x27
#define I2C_TIMEOUT_MS  50

// ---------------- Parameter Akuisisi & FSM ----------------
#define N_SAMPLES        256
#define SAMPLE_US        2000    // 500 Hz
#define TELEMETRY_MS     2000
#define GRACE_MS         5000    // Grace period pasca start/reset (ms)
#define MAINT_STREAK_REQ 2       // Persistence filter: 2x konfirmasi MAINTENANCE
#define HOLD_MS          2000    // Tahan tombol 2 s = RESET relay
#define MQTT_RETRY_MS    5000
#define PWM_FIXED        255

// ---------------- Status Sistem (4 Kelas + State Khusus) ----------------
enum Status {
  ST_NO_DATA = 0,
  ST_IDLE,
  ST_HEALTHY,
  ST_WATCH,
  ST_MAINTENANCE,
  ST_SENSOR_ERR
};

inline const char* statusText(Status s) {
  switch (s) {
    case ST_IDLE:        return "IDLE";
    case ST_HEALTHY:     return "HEALTHY";
    case ST_WATCH:       return "WATCH";
    case ST_MAINTENANCE: return "MAINTENANCE";
    case ST_SENSOR_ERR:  return "SENSOR_ERR";
    default:             return "NO DATA";
  }
}
