#pragma once
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include "config.h"
#include "feature_extract.h"
#include "safety_fsm.h"

// ============================================================
// Modul Komunikasi WiFi & MQTT Non-Blocking (HiveMQ)
// ============================================================

inline WiFiClient netClient;
inline PubSubClient mqtt(netClient);
inline uint32_t lastMqttTryMs = 0;

inline void onMqttMessage(char* topic, byte* payload, unsigned int len) {
  (void)topic;
  JsonDocument doc;
  if (deserializeJson(doc, payload, len)) {
    Serial.println("[MQTT] JSON rusak, diabaikan");
    return;
  }
  if (doc["cmd"].is<const char*>()) {
    const char* cmd = doc["cmd"];
    Serial.printf("[MQTT] cmd=%s\n", cmd);
    if (strcmp(cmd, "ACK") == 0)          doAck();
    else if (strcmp(cmd, "RESTART") == 0) doRestart();
    else if (strcmp(cmd, "CUTOFF") == 0)  triggerCutoff(ST_MAINTENANCE, 1.0f);  // Jalur fallback
  }
}

inline void mqttInit() {
  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMqttMessage);
  mqtt.setBufferSize(768);
  mqtt.setKeepAlive(15);
}

inline void mqttMaintain() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (mqtt.connected()) {
    mqtt.loop();
    return;
  }
  if (millis() - lastMqttTryMs < MQTT_RETRY_MS) return;
  lastMqttTryMs = millis();

  String clientId = "seismopulse-" + String((uint32_t)ESP.getEfuseMac(), HEX);
  Serial.print("[MQTT] connect... ");
  bool ok = mqtt.connect(clientId.c_str(), TOPIC_SERVICE, 1, true, "{\"online\":false}");
  if (ok) {
    Serial.println("OK");
    mqtt.publish(TOPIC_SERVICE, "{\"online\":true}", true);
    mqtt.subscribe(TOPIC_COMMAND, 1);
  } else {
    Serial.printf("gagal rc=%d (offline fail-safe aktif)\n", mqtt.state());
  }
}

inline void publishTelemetry(const char* sessionId, float temp, float hum, float hz) {
  if (!mqtt.connected()) return;

  JsonDocument doc;
  doc["timestamp"]    = millis() / 1000.0;
  doc["session_id"]   = sessionId;
  doc["pwm"]          = PWM_FIXED;
  doc["edge_status"]  = statusText(currentStatus);
  doc["confidence"]   = currentConf;
  doc["infer_us"]     = lastInferUs;
  doc["relay_locked"] = relayLocked;

  const char* ax[3] = {"x", "y", "z"};
  char key[12];
  for (int a = 0; a < 3; a++) {
    int base = a * 4;
    snprintf(key, sizeof(key), "rms_%s", ax[a]);   doc[key] = featFlat[base + 0];
    snprintf(key, sizeof(key), "p2p_%s", ax[a]);   doc[key] = featFlat[base + 1];
    snprintf(key, sizeof(key), "kurt_%s", ax[a]);  doc[key] = featFlat[base + 2];
    snprintf(key, sizeof(key), "crest_%s", ax[a]); doc[key] = featFlat[base + 3];
  }
  doc["temp"] = temp;
  doc["hum"]  = hum;

  char out[768];
  serializeJson(doc, out, sizeof(out));
  bool ok = mqtt.publish(TOPIC_TELEMETRY, out);
  Serial.printf("[TX %s] fs=%.0fHz status=%s infer=%luus\n",
                ok ? "OK" : "FAIL", hz, statusText(currentStatus), (unsigned long)lastInferUs);
}
