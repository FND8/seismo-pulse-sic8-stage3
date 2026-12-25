#pragma once
#include <Wire.h>
#include "config.h"

// ============================================================
// Modul Sensor IMU (MPU6050) + I2C Fault Handling
// ============================================================

inline int16_t imuBuf[N_SAMPLES][3];

inline void mpuWrite(uint8_t reg, uint8_t val) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(reg);
  Wire.write(val);
  Wire.endTransmission();
}

inline bool mpuInit() {
  Wire.begin(PIN_SDA, PIN_SCL);
  Wire.setClock(100000);
  Wire.setTimeOut(I2C_TIMEOUT_MS);

  Wire.beginTransmission(MPU_ADDR);
  if (Wire.endTransmission() != 0) return false;

  mpuWrite(0x6B, 0x01);  // Bangun, clock PLL gyro X
  delay(50);
  mpuWrite(0x1A, 0x01);  // DLPF 184 Hz (internal rate 1 kHz)
  mpuWrite(0x19, 0x01);  // Sample rate 1 kHz / (1+1) = 500 Hz
  mpuWrite(0x1C, 0x10);  // +-8g (4096 LSB/g)

  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x75);      // WHO_AM_I
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, 1) != 1) return false;
  uint8_t who = Wire.read();
  Serial.printf("[MPU] WHO_AM_I=0x%02X\n", who);
  return true;
}

inline bool mpuReadRaw(int16_t* x, int16_t* y, int16_t* z) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom(MPU_ADDR, 6) != 6) return false;
  uint8_t b[6];
  for (int i = 0; i < 6; i++) b[i] = Wire.read();
  *x = (int16_t)((b[0] << 8) | b[1]);
  *y = (int16_t)((b[2] << 8) | b[3]);
  *z = (int16_t)((b[4] << 8) | b[5]);
  return true;
}

// Ambil 256 sampel @ 500 Hz. Return false jika terjadi I2C error (kabel lepas/timeout).
inline bool acquireWindow(float* actualHz) {
  int errors = 0;
  uint32_t t0 = micros();
  for (int i = 0; i < N_SAMPLES; i++) {
    while ((uint32_t)(micros() - t0) < (uint32_t)i * SAMPLE_US) { }
    if (!mpuReadRaw(&imuBuf[i][0], &imuBuf[i][1], &imuBuf[i][2])) {
      errors++;
      if (errors >= 3) break;  // Fail-fast saat kabel I2C terlepas
    }
  }
  uint32_t dt = micros() - t0;
  *actualHz = (dt > 0) ? ((N_SAMPLES - 1) * 1e6f / dt) : 0.0f;
  if (errors > 0) Serial.printf("[MPU] %d error I2C\n", errors);
  return errors == 0;
}
