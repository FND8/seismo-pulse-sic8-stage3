// ============================================================
// SeismoPulse v4.0 (Stage 4) - Main Firmware Modular (ESP32)
// Board  : ESP32 Dev Module (Arduino-ESP32 Core 4.0.0)
// Library: PubSubClient, ArduinoJson v7, DHT sensor library,
//          LiquidCrystal_I2C
// ============================================================

#include <DHT.h>
#include "config.h"
#include "sensor_imu.h"
#include "feature_extract.h"
#include "seismopulse_rf.h"
#include "safety_fsm.h"
#include "mqtt_comm.h"

DHT dht(PIN_DHT, DHT11);

char sessionId[24] = "s00";
float lastTemp = NAN, lastHum = NAN;
uint32_t lastCycleMs = 0;

void pollSerial() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() < 3) return;
  if (toupper(line[0]) == 'S') {
    String arg = line.substring(2);
    arg.trim();
    arg.toCharArray(sessionId, sizeof(sessionId));
    Serial.printf("[SERIAL] session_id=%s\n", sessionId);
  }
}

void setup() {
  Serial.begin(115200);
  Serial.setTimeout(50);
  delay(300);
  Serial.println("\n=== SeismoPulse v4.0 (Stage 4) boot ===");

  fsmInit();
  dht.begin();

  if (!mpuInit()) {
    Serial.println("[ERROR] MPU6050 tidak terdeteksi di 0x68");
    handleSensorFault();
  }

  mqttInit();
  Serial.println("Perintah serial: S <session_id>");
}

void loop() {
  mqttMaintain();  // Non-blocking: inferensi tetap berjalan walau Wi-Fi/MQTT mati
  pollButton();
  pollSerial();

  uint32_t now = millis();
  if (!relayLocked && (now - lastCycleMs >= TELEMETRY_MS)) {
    lastCycleMs = now;
    float hz = 0.0f;

    if (!acquireWindow(&hz)) {
      handleSensorFault();
    } else {
      computeFeatures();
      if (!featuresValid()) {
        handleSensorFault();
      } else {
        float conf = 0.0f;
        Status pred = runEdgeInference(featFlat, &conf, &lastInferUs);
        applyInferenceResult(pred, conf);

        float t = dht.readTemperature();
        float h = dht.readHumidity();
        if (!isnan(t)) lastTemp = t;
        if (!isnan(h)) lastHum = h;

        publishTelemetry(sessionId, lastTemp, lastHum, hz);

    }
  }

  updateOutputs();
  updateLcd(sessionId, WiFi.status() == WL_CONNECTED, mqtt.connected());
}
