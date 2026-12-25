#pragma once
#include "config.h"

// ============================================================
// PLACEHOLDER STUB MODEL EMLEARN (seismopulse_rf.h)
// Akan diganti dengan file hasil ekspor emlearn dari William
// beserta header pendukung eml_trees.h pada Tahap 2.
// ============================================================

// Urutan kelas model 4-kelas: 0=IDLE, 1=HEALTHY, 2=WATCH, 3=MAINTENANCE
inline Status runEdgeInference(const float* features12, float* outConf, uint32_t* outInferUs) {
  uint32_t t0 = micros();
  (void)features12;
  // Stub sementara sebelum model William masuk: kembalikan IDLE
  *outConf = 1.0f;
  *outInferUs = micros() - t0;
  return ST_IDLE;
}
