#pragma once

#include <stddef.h>

#if USE_TFLM
// Replace these with your real model from Edge Impulse or TFLite Micro export.
extern const unsigned char* g_tflm_model;
extern const size_t g_tflm_model_len;
#endif

