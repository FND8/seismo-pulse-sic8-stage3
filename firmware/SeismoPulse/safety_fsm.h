#pragma once
#include <LiquidCrystal_I2C.h>
#include "config.h"

// ============================================================
// Safety FSM: Relay Auto-Cutoff, Persistence Filter, Latched Lock,
// Tombol ACK/RESET, LED, Buzzer, dan LCD 16x2
// ============================================================

inline LiquidCrystal_I2C lcd(LCD_ADDR, 16, 2);

inline Status currentStatus = ST_NO_DATA;
inline float currentConf = 0.0f;
inline uint32_t lastInferUs = 0;

inline bool relayLocked = false;
inline bool buzzerOn = false;
inline bool inGracePeriod = true;
inline uint32_t graceStartMs = 0;
inline uint8_t maintStreak = 0;

// Debounce tombol fisik GPIO 13
inline bool btnDown = false;
inline bool btnHoldDone = false;
inline uint32_t btnSinceMs = 0;
inline uint32_t lastLcdMs = 0;

inline void setRelayMotor(bool motorOn) {
  bool pinLevel = RELAY_ACTIVE_LOW ? !motorOn : motorOn;
  digitalWrite(PIN_RELAY, pinLevel ? HIGH : LOW);
}

inline void lcdLine(uint8_t row, const char* text) {
  char line[17];
  snprintf(line, sizeof(line), "%-16s", text);
  lcd.setCursor(0, row);
  lcd.print(line);
}

inline void fsmInit() {
  pinMode(PIN_RELAY, OUTPUT);
  setRelayMotor(true);  // Motor aktif saat boot (dalam grace period)

  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_BTN, INPUT_PULLUP);

  lcd.init();
  lcd.backlight();
  lcdLine(0, "SeismoPulse v4.0");
  lcdLine(1, "boot...");

  inGracePeriod = true;
  graceStartMs = millis();
  maintStreak = 0;
}

inline void triggerCutoff(Status reason, float conf) {
  currentStatus = reason;
  currentConf = conf;
  relayLocked = true;
  buzzerOn = true;
  setRelayMotor(false);  // Engineering Control: putus daya motor (COM-NO terbuka)
  Serial.printf("[SAFETY] CUTOFF TERKUNCI (%s)\n", statusText(reason));
}

inline void applyInferenceResult(Status pred, float conf) {
  if (relayLocked) return;  // Latched: abaikan prediksi baru sampai RESET

  uint32_t now = millis();
  if (inGracePeriod && (now - graceStartMs >= GRACE_MS)) {
    inGracePeriod = false;
    Serial.println("[SAFETY] Grace period selesai");
  }

  currentStatus = pred;
  currentConf = conf;

  if (inGracePeriod && pred == ST_MAINTENANCE) {
    maintStreak = 0;
    Serial.println("[SAFETY] MAINTENANCE diabaikan (grace period)");
    return;
  }

  if (pred == ST_MAINTENANCE) {
    maintStreak++;
    Serial.printf("[SAFETY] Streak MAINTENANCE = %u/%u\n", maintStreak, MAINT_STREAK_REQ);
    if (maintStreak >= MAINT_STREAK_REQ) {
      triggerCutoff(ST_MAINTENANCE, conf);
    }
  } else {
    maintStreak = 0;
  }
}

inline void handleSensorFault() {
  maintStreak = 0;
  triggerCutoff(ST_SENSOR_ERR, 0.0f);
}

inline void doAck() {
  if (buzzerOn) {
    buzzerOn = false;
    Serial.println("[ACK] Buzzer dibisukan");
  }
}

inline void doRestart() {
  if (!relayLocked) {
    Serial.println("[RESET] Diabaikan (relay tidak terkunci)");
    return;
  }
  relayLocked = false;
  buzzerOn = false;
  maintStreak = 0;
  currentStatus = ST_NO_DATA;
  inGracePeriod = true;
  graceStartMs = millis();
  setRelayMotor(true);  // Lepas kunci hanya atas perintah eksplisit operator
  Serial.println("[RESET] Kunci relay dilepas, grace period dimulai");
}

inline void pollButton() {
  bool pressed = (digitalRead(PIN_BTN) == LOW);
  uint32_t now = millis();

  if (pressed && !btnDown) {
    btnDown = true;
    btnHoldDone = false;
    btnSinceMs = now;
  } else if (pressed && btnDown) {
    if (!btnHoldDone && (now - btnSinceMs >= HOLD_MS)) {
      btnHoldDone = true;
      Serial.println("[BTN] Tahan 2s -> RESET");
      doRestart();
    }
  } else if (!pressed && btnDown) {
    btnDown = false;
    uint32_t held = now - btnSinceMs;
    if (!btnHoldDone && held >= 50) {
      doAck();
    }
  }
}

inline void updateOutputs() {
  bool blink = (millis() / 500) % 2;
  bool green = false, red = false;

  if (relayLocked || currentStatus == ST_SENSOR_ERR) {
    red = true;
  } else if (currentStatus == ST_HEALTHY) {
    green = true;
  } else if (currentStatus == ST_WATCH) {
    red = blink;
  }

  digitalWrite(PIN_LED_GREEN, green);
  digitalWrite(PIN_LED_RED, red);
  digitalWrite(PIN_BUZZER, buzzerOn && blink);
}

inline void updateLcd(const char* sessionId, bool wifiOk, bool mqttOk) {
  if (millis() - lastLcdMs < 500) return;
  lastLcdMs = millis();

  char l1[24], l2[24];
  if (currentStatus == ST_SENSOR_ERR) {
    snprintf(l1, sizeof(l1), "SENSOR ERR");
    snprintf(l2, sizeof(l2), "CEK KABEL & RST");
  } else if (relayLocked) {
    snprintf(l1, sizeof(l1), "STOP! BAHAYA!");
    snprintf(l2, sizeof(l2), buzzerOn ? "CEK BILAH | ACK" : "TAHAN BTN 2s");
  } else if (currentStatus == ST_HEALTHY) {
    snprintf(l1, sizeof(l1), "AMAN %3d%%", (int)(currentConf * 100));
    snprintf(l2, sizeof(l2), "%s W%c M%c", sessionId, wifiOk ? '+' : '-', mqttOk ? '+' : '-');
  } else if (currentStatus == ST_WATCH) {
    snprintf(l1, sizeof(l1), "CEK BILAH %3d%%", (int)(currentConf * 100));
    snprintf(l2, sizeof(l2), "%s W%c M%c", sessionId, wifiOk ? '+' : '-', mqttOk ? '+' : '-');
  } else if (currentStatus == ST_IDLE) {
    snprintf(l1, sizeof(l1), "IDLE (MATI)");
    snprintf(l2, sizeof(l2), "%s W%c M%c", sessionId, wifiOk ? '+' : '-', mqttOk ? '+' : '-');
  } else {
    snprintf(l1, sizeof(l1), "NO DATA");
    snprintf(l2, sizeof(l2), "%s W%c M%c", sessionId, wifiOk ? '+' : '-', mqttOk ? '+' : '-');
  }
  lcdLine(0, l1);
  lcdLine(1, l2);
}
