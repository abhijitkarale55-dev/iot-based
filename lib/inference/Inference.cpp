#include "Inference.h"
#include <math.h>

#if USE_TFLM
#include "model_data.h"

static constexpr size_t NUM_INPUTS = 7;   // ax, ay, az, gx, gy, gz, tempC
static constexpr size_t NUM_OUTPUTS = 2;  // normal, abnormal
static constexpr size_t TENSOR_ARENA_SIZE = 10 * 1024;

static Eloquent::TinyML::TensorFlowLite<NUM_INPUTS, NUM_OUTPUTS, TENSOR_ARENA_SIZE> tinyml;
static bool tflmInitialized = false;

static bool ensureTFLM() {
  if (tflmInitialized) return true;
  if (g_tflm_model == nullptr || g_tflm_model_len == 0) return false;
  tflmInitialized = tinyml.begin(g_tflm_model, g_tflm_model_len);
  return tflmInitialized;
}
#endif

static bool heuristicScores(
  float ax, float ay, float az, float gx, float gy, float gz, float t,
  float &scoreNormal, float &scoreAbnormal
) {
  float accelMag = sqrtf(ax*ax + ay*ay + az*az);
  float gyroMag  = sqrtf(gx*gx + gy*gy + gz*gz);
  float vibScore = accelMag + 0.1f * gyroMag;
  bool abnormal = vibScore > 20.0f || t > 70.0f;
  scoreAbnormal = abnormal ? 0.9f : 0.1f;
  scoreNormal = 1.0f - scoreAbnormal;
  return abnormal;
}

bool computeHealthScores(
  float ax, float ay, float az, float gx, float gy, float gz, float t,
  float &scoreNormal, float &scoreAbnormal
) {
#if USE_TFLM
  if (ensureTFLM()) {
    float input[NUM_INPUTS] = { ax, ay, az, gx, gy, gz, t };
    float output[NUM_OUTPUTS] = { 0 };

    // In case the model expects normalized inputs, consider applying scaling
    // before prediction. This is model-dependent and should mirror training.
    tinyml.predict(input, output);

    scoreNormal = output[0];
    scoreAbnormal = output[1];
    return scoreAbnormal >= scoreNormal;
  }
#endif
  return heuristicScores(ax, ay, az, gx, gy, gz, t, scoreNormal, scoreAbnormal);
}

