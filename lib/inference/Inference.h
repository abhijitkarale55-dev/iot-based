#pragma once

#include <stddef.h>

// Computes Normal vs Abnormal scores in [0,1] and returns true if abnormal.
// This function uses TensorFlow Lite Micro when USE_TFLM==1 and a model is provided,
// otherwise it falls back to a simple heuristic.
bool computeHealthScores(
  float accelX,
  float accelY,
  float accelZ,
  float gyroX,
  float gyroY,
  float gyroZ,
  float temperatureC,
  float &scoreNormal,
  float &scoreAbnormal
);

