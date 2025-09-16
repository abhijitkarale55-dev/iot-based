#pragma once
// Placeholder scaler parameters. After training, copy models/scaler_params.h over this file.
static const int SCALER_NUM_FEATURES = 6;
static const float SCALER_MEAN[SCALER_NUM_FEATURES] = {1500.0f, 60.0f, 25.0f, 300.0f, 12.0f, 0.1f};
static const float SCALER_STD[SCALER_NUM_FEATURES] = {300.0f, 15.0f, 5.0f, 80.0f, 6.0f, 0.3f};
