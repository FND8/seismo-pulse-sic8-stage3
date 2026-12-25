#pragma once
#include <math.h>
#include "config.h"
#include "sensor_imu.h"

// ============================================================
// Ekstraksi 12 Fitur Getaran (rms, p2p, kurt, crest x X,Y,Z)
// ============================================================

// Urutan rata sesuai kontrak model:
// [0..3]=X (rms,p2p,kurt,crest), [4..7]=Y, [8..11]=Z
inline float featFlat[12];

inline void computeFeatures() {
  for (int a = 0; a < 3; a++) {
    double mean = 0.0;
    for (int i = 0; i < N_SAMPLES; i++) mean += imuBuf[i][a];
    mean /= N_SAMPLES;

    double m2 = 0.0, m4 = 0.0, vmax = -1e9, vmin = 1e9, amax = 0.0;
    for (int i = 0; i < N_SAMPLES; i++) {
      double d = (imuBuf[i][a] - mean) / 4096.0;  // skala +-8g -> g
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
    int base = a * 4;
    featFlat[base + 0] = (float)rms;
    featFlat[base + 1] = (float)(vmax - vmin);
    featFlat[base + 2] = (m2 > 0.0) ? (float)(m4 / (m2 * m2)) : 0.0f;
    featFlat[base + 3] = (rms > 0.0) ? (float)(amax / rms) : 0.0f;
  }
}

inline bool featuresValid() {
  for (int i = 0; i < 12; i++) {
    if (!isfinite(featFlat[i])) return false;
  }
  return true;
}
