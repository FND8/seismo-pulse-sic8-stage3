// ============================================================
// SeismoPulse v3 - Firmware ESP32 (Stage 3, PRD v0.2)
// Tugas firmware: akuisisi getaran -> 12 fitur -> MQTT telemetry,
// lalu menjalankan aktuator sesuai status dari service inference.
// Keputusan HEALTHY/WATCH/MAINTENANCE TIDAK dibuat di sini (dari model ML).
//
// Board  : ESP32 DevKit, Arduino-ESP32 core 4.0.0
// Library: PubSubClient, ArduinoJson v7, DHT sensor library (Adafruit),
//          LiquidCrystal_I2C (Frank de Brabander)
// Serial : 115200. Perintah:  S <session_id>
// Motor  : disambung LANGSUNG ke baterai (tanpa L298N). ESP32 tidak bisa
//          menghidupkan/mematikan motor; saat MAINTENANCE cabut manual.
// ============================================================

#include <Wire.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include <DHT.h>
#include <LiquidCrystal_I2C.h>

// ---------------- WiFi ----------------
// Isi sebelum upload. Kosongkan lagi sebelum kode dibagikan / di-commit ke GitHub.
#define WIFI_SSID  ""
#define WIFI_PASS  ""

// ---------------- Broker MQTT publik (tanpa TLS, tanpa login) ----------------
#define MQTT_HOST  "broker.hivemq.com"
#define MQTT_PORT  1883

// ---------------- Pin (Tabel pin PRD) ----------------
#define PIN_SDA        21
#define PIN_SCL        22
#define PIN_DHT        14
#define PIN_BTN        13
#define PIN_BUZZER     33
#define PIN_LED_GREEN  16
#define PIN_LED_RED     4

// ---------------- Alamat I2C ----------------
#define MPU_ADDR  0x68
#define LCD_ADDR  0x27

// ---------------- Parameter ----------------
#define N_SAMPLES        256      // sampel per jendela
#define SAMPLE_US        2000     // 2000 us = 500 Hz
#define TELEMETRY_MS     2000     // telemetry tiap 2 detik
#define PWM_FIXED        255      // motor langsung ke baterai = selalu penuh
#define CMD_TIMEOUT_MS   10000    // tanpa command 10 s -> LCD "NO DATA"
#define PROBATION_MS     10000    // setelah lepas kunci
#define HOLD_MS          2000     // tahan tombol 2 s = RESTART
#define MQTT_RETRY_MS    5000

// ---------------- Topik MQTT ----------------
#define TOPIC_PREFIX     "sic8/samsul/predictive"
#define TOPIC_TELEMETRY  TOPIC_PREFIX "/telemetry"
#define TOPIC_COMMAND    TOPIC_PREFIX "/command"
#define TOPIC_SERVICE    TOPIC_PREFIX "/service"

// ---------------- Objek ----------------
WiFiClient net;
PubSubClient mqtt(net);
DHT dht(PIN_DHT, DHT11);
LiquidCrystal_I2C lcd(LCD_ADDR, 16, 2);

// ---------------- State ----------------
enum Status { NO_DATA, HEALTHY, WATCH, MAINTENANCE };
Status status = NO_DATA;
float confidence = 0;

bool locked = false;            // terkunci setelah MAINTENANCE
bool buzzerOn = false;          // bunyi sampai ACK
bool inProbation = false;
uint32_t probationStart = 0;
bool haveCmd = false;           // pernah terima status dari service?
uint32_t lastCmdMs = 0;

char sessionId[24] = "s00";
float lastTemp = NAN, lastHum = NAN;

// buffer sampel mentah (int16 cukup, hemat RAM)
int16_t buf[N_SAMPLES][3];

// fitur: [sumbu][0=rms,1=p2p,2=kurt,3=crest]
float feat[3][4];

// ============================================================
// Util
// ============================================================
const char* statusText(Status s) {
  switch (s) {
    case HEALTHY:     return "HEALTHY";
    case WATCH:       return "WATCH";
    case MAINTENANCE: return "MAINTENANCE";
    default:          return "NO DATA";
  }
}

Status parseStatus(const char* s) {
  if (strcmp(s, "HEALTHY") == 0)     return HEALTHY;
  if (strcmp(s, "WATCH") == 0)       return WATCH;
  if (strcmp(s, "MAINTENANCE") == 0) return MAINTENANCE;
  return NO_DATA;
}

// ============================================================
// MPU6050 (register langsung)
// ============================================================
void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

bool mpuInit() {
  Wire.beginTransmission(MPU_ADDR);
  if (Wire.endTransmission() != 0) return false;   // tidak ada ACK di 0x68

  mpuWrite(0x6B, 0x01);  // PWR_MGMT_1: bangun, clock PLL gyro X
  delay(50);
  mpuWrite(0x1A, 0x01);  // CONFIG: DLPF 184 Hz (rate internal 1 kHz)
  mpuWrite(0x19, 0x01);  // SMPLRT_DIV: 1 kHz / (1+1) = 500 Hz
  mpuWrite(0x1C, 0x10);  // ACCEL_CONFIG: +-8 g (4096 LSB/g)

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);      // WHO_AM_I
  Wire.endTransmission(false);
  Wire.requestFrom(MPU_ADDR, 1);
  uint8_t who = Wire.read();
  Serial.printf("[MPU] WHO_AM_I=0x%02X\n", who);  // 0x68 asli; klon bisa 0x70/0x98
  return true;
}

bool mpuReadRaw(int16_t* x, int16_t* y, int16_t* z) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);  // ACCEL_XOUT_H
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, 6) != 6) return false;
  uint8_t b[6];
  for (int i = 0; i < 6; i++) b[i] = Wire.read();
  *x = (int16_t)((b[0] << 8) | b[1]);
  *y = (int16_t)((b[2] << 8) | b[3]);
  *z = (int16_t)((b[4] << 8) | b[5]);
  return true;
}

// Ambil 256 sampel @ 500 Hz (blocking ~0,5 s). Return false bila ada error I2C.
bool acquireWindow(float* actualHz) {
  int errors = 0;
  uint32_t t0 = micros();
  for (int i = 0; i < N_SAMPLES; i++) {
    while ((uint32_t)(micros() - t0) < (uint32_t)i * SAMPLE_US) { }
    if (!mpuReadRaw(&buf[i][0], &buf[i][1], &buf[i][2])) errors++;
  }
  uint32_t dt = micros() - t0;
  *actualHz = (N_SAMPLES - 1) * 1e6f / dt;
  if (errors > 0) Serial.printf("[MPU] %d error I2C, jendela dibuang\n", errors);
  return errors == 0;
}

// ============================================================
// 12 fitur: rms, p2p, kurt (Pearson, tanpa -3), crest. Satuan g.
// ============================================================
void computeFeatures() {
  for (int a = 0; a < 3; a++) {
    // 1) rata-rata sumbu (menghapus gravitasi & offset)
    double mean = 0;
    for (int i = 0; i < N_SAMPLES; i++) mean += buf[i][a];
    mean /= N_SAMPLES;

    // 2) momen dari sinyal yang sudah dikurangi rata-rata
    double m2 = 0, m4 = 0, vmax = -1e9, vmin = 1e9, amax = 0;
    for (int i = 0; i < N_SAMPLES; i++) {
      double d = (buf[i][a] - mean) / 4096.0;   // ke satuan g
      double d2 = d * d;
      m2 += d2;
      m4 += d2 * d2;
      if (d > vmax) vmax = d;
      if (d < vmin) vmin = d;
      if (fabs(d) > amax) amax = fabs(d);
    }
    m2 /= N_SAMPLES;
    m4 /= N_SAMPLES;

    double rms = sqrt(m2);
    feat[a][0] = rms;
    feat[a][1] = vmax - vmin;
    feat[a][2] = (m2 > 0) ? m4 / (m2 * m2) : 0;
    feat[a][3] = (rms > 0) ? amax / rms : 0;
  }
}

// ============================================================
// WiFi & MQTT
// ============================================================
uint32_t lastMqttTry = 0;

void handleCommand(const char* cmd);
void handleStatus(Status s, float conf);

void onMqtt(char* topic, byte* payload, unsigned int len) {
  JsonDocument doc;
  DeserializationError err = deserializeJson(doc, payload, len);
  if (err) {
    Serial.printf("[MQTT] JSON rusak: %s\n", err.c_str());
    return;
  }
  if (doc["cmd"].is<const char*>()) {
    handleCommand(doc["cmd"]);
  } else if (doc["status"].is<const char*>()) {
    handleStatus(parseStatus(doc["status"]), doc["confidence"] | 0.0f);
  } else {
    Serial.println("[MQTT] pesan tanpa cmd/status, diabaikan");
  }
}

void mqttMaintain() {
  if (WiFi.status() != WL_CONNECTED) return;   // WiFi auto-reconnect sendiri
  if (mqtt.connected()) { mqtt.loop(); return; }
  if (millis() - lastMqttTry < MQTT_RETRY_MS) return;
  lastMqttTry = millis();

  String clientId = "seismopulse-" + String((uint32_t)ESP.getEfuseMac(), HEX);
  Serial.print("[MQTT] connect... ");
  // Last Will: retained "offline" di /service
  bool ok = mqtt.connect(clientId.c_str(),
                         TOPIC_SERVICE, 1, true, "{\"online\":false}");
  if (ok) {
    Serial.println("OK");
    mqtt.publish(TOPIC_SERVICE, "{\"online\":true}", true);
    mqtt.subscribe(TOPIC_COMMAND, 1);
  } else {
    Serial.printf("gagal rc=%d\n", mqtt.state());
  }
}

void publishTelemetry(float hz) {
  JsonDocument doc;
  doc["timestamp"]  = millis() / 1000.0;
  doc["session_id"] = sessionId;
  doc["pwm"]        = PWM_FIXED;   // tetap ada supaya skema telemetry sama
  const char* ax[3] = {"x", "y", "z"};
  char key[12];
  for (int a = 0; a < 3; a++) {
    snprintf(key, sizeof(key), "rms_%s", ax[a]);   doc[key] = feat[a][0];
    snprintf(key, sizeof(key), "p2p_%s", ax[a]);   doc[key] = feat[a][1];
    snprintf(key, sizeof(key), "kurt_%s", ax[a]);  doc[key] = feat[a][2];
    snprintf(key, sizeof(key), "crest_%s", ax[a]); doc[key] = feat[a][3];
  }
  doc["temp"] = lastTemp;   // NaN -> null
  doc["hum"]  = lastHum;

  char out[768];
  serializeJson(doc, out, sizeof(out));
  bool ok = mqtt.connected() && mqtt.publish(TOPIC_TELEMETRY, out);   // QoS 0
  Serial.printf("[TX %s] fs=%.0fHz %s\n", ok ? "OK" : "FAIL", hz, out);
}

// ============================================================
// Logika status & perintah
// ============================================================
void handleStatus(Status s, float conf) {
  haveCmd = true;
  lastCmdMs = millis();

  if (locked) {   // terkunci: status baru diabaikan
    Serial.printf("[CMD] %s diabaikan (terkunci)\n", statusText(s));
    return;
  }
  if (inProbation && s == MAINTENANCE) {   // motor baru dipasang / pesan lama
    Serial.println("[CMD] MAINTENANCE diabaikan (probation)");
    return;
  }

  status = s;
  confidence = conf;
  Serial.printf("[CMD] status=%s conf=%.2f\n", statusText(s), conf);

  if (s == MAINTENANCE) {
    locked = true;
    buzzerOn = true;
    Serial.println("[LOCK] CABUT BATERAI MOTOR, telemetry berhenti");
  }
}

void doAck() {
  if (buzzerOn) {
    buzzerOn = false;
    Serial.println("[ACK] buzzer dibisukan");
  }
}

void doRestart() {
  if (!locked) {
    Serial.println("[RESTART] diabaikan (tidak terkunci)");
    return;
  }
  locked = false;
  buzzerOn = false;
  status = NO_DATA;
  inProbation = true;
  probationStart = millis();
  Serial.println("[RESTART] kunci dilepas, pasang lagi motor, probation 10 s");
}

void handleCommand(const char* cmd) {
  Serial.printf("[CMD] cmd=%s\n", cmd);
  if (strcmp(cmd, "ACK") == 0)          doAck();
  else if (strcmp(cmd, "RESTART") == 0) doRestart();
  else Serial.println("[CMD] cmd tidak dikenal");
}

// ============================================================
// Tombol: tekan singkat = ACK, tahan 2 s = RESTART (saat terkunci)
// ============================================================
bool btnDown = false;
bool holdDone = false;
uint32_t btnSince = 0;

void pollButton() {
  bool pressed = (digitalRead(PIN_BTN) == LOW);
  uint32_t now = millis();

  if (pressed && !btnDown) {           // mulai ditekan
    btnDown = true;
    holdDone = false;
    btnSince = now;
  } else if (pressed && btnDown) {     // sedang ditahan
    if (!holdDone && now - btnSince >= HOLD_MS) {
      holdDone = true;
      Serial.println("[BTN] ditahan 2 s");
      doRestart();
    }
  } else if (!pressed && btnDown) {    // dilepas
    btnDown = false;
    uint32_t held = now - btnSince;
    if (held >= 50) Serial.printf("[BTN] dilepas setelah %lu ms\n", (unsigned long)held);
    if (!holdDone && held >= 50) doAck();   // >= 50 ms = debounce sederhana
  }
}

// ============================================================
// Output: LED, buzzer, LCD
// ============================================================
void updateOutputs() {
  uint32_t now = millis();
  bool blink = (now / 500) % 2;

  bool green = false, red = false;
  if (locked)                  red = true;            // MAINTENANCE terkunci
  else if (status == HEALTHY)  green = true;
  else if (status == WATCH)    red = blink;
  digitalWrite(PIN_LED_GREEN, green);
  digitalWrite(PIN_LED_RED, red);

  digitalWrite(PIN_BUZZER, buzzerOn && blink);        // bunyi putus-putus
}

uint32_t lastLcd = 0;

void lcdLine(uint8_t row, const char* text) {
  char line[17];
  snprintf(line, sizeof(line), "%-16s", text);   // pad spasi agar sisa teks hilang
  lcd.setCursor(0, row);
  lcd.print(line);
}

void updateLcd() {
  if (millis() - lastLcd < 500) return;
  lastLcd = millis();
  char l1[24], l2[24];

  if (locked) {
    snprintf(l1, sizeof(l1), "MAINT %3d%%", (int)(confidence * 100));
    snprintf(l2, sizeof(l2), buzzerOn ? "CABUT MOTOR! ACK" : "TAHAN BTN 2s");
  } else if (inProbation) {
    uint32_t left = (PROBATION_MS - (millis() - probationStart)) / 1000 + 1;
    snprintf(l1, sizeof(l1), "PROBATION %lus", (unsigned long)left);
    snprintf(l2, sizeof(l2), "%s", statusText(status));
  } else if (status == NO_DATA) {
    snprintf(l1, sizeof(l1), "NO DATA");
    snprintf(l2, sizeof(l2), "%s W%c M%c", sessionId,
             WiFi.status() == WL_CONNECTED ? '+' : '-',
             mqtt.connected() ? '+' : '-');
  } else {
    snprintf(l1, sizeof(l1), "%s %3d%%", statusText(status), (int)(confidence * 100));
    snprintf(l2, sizeof(l2), "%s", sessionId);
  }
  lcdLine(0, l1);
  lcdLine(1, l2);
}

// ============================================================
// Serial: "S <id>"
// ============================================================
void pollSerial() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() < 3) return;

  char c = toupper(line[0]);
  String arg = line.substring(2);
  arg.trim();

  if (c == 'S') {
    arg.toCharArray(sessionId, sizeof(sessionId));
    Serial.printf("[SERIAL] session_id=%s\n", sessionId);
  } else {
    Serial.println("[SERIAL] perintah: S <id>");
  }
}

// ============================================================
// Setup & loop
// ============================================================
void setup() {
  Serial.begin(115200);
  Serial.setTimeout(50);
  delay(300);
  Serial.println("\n=== SeismoPulse v3 boot ===");

  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_BTN, INPUT_PULLUP);

  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);

  lcd.init();
  lcd.backlight();
  lcdLine(0, "SeismoPulse v3");
  lcdLine(1, "boot...");

  if (!mpuInit()) {
    Serial.println("[ERROR] MPU6050 tidak terdeteksi di 0x68");
    lcdLine(1, "MPU6050 ERROR");
    while (true) {                       // berhenti, LED merah kedip cepat
      digitalWrite(PIN_LED_RED, !digitalRead(PIN_LED_RED));
      delay(150);
    }
  }

  dht.begin();

  WiFi.mode(WIFI_STA);
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);

  mqtt.setServer(MQTT_HOST, MQTT_PORT);
  mqtt.setCallback(onMqtt);
  mqtt.setBufferSize(768);
  mqtt.setKeepAlive(15);

  Serial.println("Perintah serial: S <session_id>");
}

uint32_t lastTelemetry = 0;
uint32_t lastWifiLog = 0;

void loop() {
  mqttMaintain();
  pollButton();
  pollSerial();

  // ambil waktu SETELAH callback MQTT/tombol jalan, supaya lastCmdMs dan
  // probationStart tidak lebih besar dari 'now' (cegah underflow uint32)
  uint32_t now = millis();

  // log status WiFi tiap 10 s saat belum tersambung
  if (WiFi.status() != WL_CONNECTED && now - lastWifiLog > 10000) {
    lastWifiLog = now;
    Serial.println("[WIFI] belum tersambung...");
  }

  // akhir probation
  if (inProbation && now - probationStart >= PROBATION_MS) {
    inProbation = false;
    Serial.println("[PROBATION] selesai");
  }

  // watchdog command: hanya ubah tampilan, status terakhir tidak mengunci
  if (haveCmd && !locked && status != NO_DATA && now - lastCmdMs > CMD_TIMEOUT_MS) {
    status = NO_DATA;
    Serial.println("[WDT] tidak ada status 10 s -> NO DATA");
  }

  // siklus telemetry tiap 2 s (berhenti saat terkunci)
  if (!locked && now - lastTelemetry >= TELEMETRY_MS) {
    lastTelemetry = now;
    float hz;
    if (acquireWindow(&hz)) {
      computeFeatures();
      float t = dht.readTemperature();
      float h = dht.readHumidity();
      if (!isnan(t)) lastTemp = t;
      if (!isnan(h)) lastHum = h;
      publishTelemetry(hz);
    }
  }

  updateOutputs();
  updateLcd();
}
