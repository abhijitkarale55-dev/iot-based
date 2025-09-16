AI-Powered Smart Greenhouse: TinyML Pipeline

Folders:
- data/: collected CSVs (e.g., greenhouse_data.csv)
- models/: saved Keras/TFLite artifacts (model.h5, model_quant.tflite)
- scripts/: Python utilities (train, generate_synth, tflite_to_header)
- export/: scaler params and generated headers (model_data.h)
- esp32/: Arduino sketch with TinyML stub
- notebooks/: optional experimentation

Quickstart:
1) python -m venv .venv && source .venv/bin/activate
2) pip install -r requirements.txt
3) python scripts/generate_synth.py --rows 4000 --out data/greenhouse_data.csv
4) python scripts/train_model.py --csv data/greenhouse_data.csv --out models --epochs 50 --quant int8
5) python scripts/tflite_to_header.py models/model_quant.tflite export/model_data.h --symbol g_model --namespace greenhouse
6) Open esp32/ sketch and build with Arduino or PlatformIO (copy export/model_data.h to the sketch folder if needed)

Notes:
- The training script saves scaler parameters to models/scaler_params.json. Use these to update the constants in esp32/scaler_params.h so on-device preprocessing matches training.
- For full int8 quantization (recommended for ESP32), use --quant int8. This produces int8 input/output TFLite compatible with TensorFlow Lite for Microcontrollers.

Docker (recommended if system Python lacks venv/TensorFlow):
1) make docker-build
2) make docker-synth  # generates data/greenhouse_data.csv
3) make docker-train  # trains and writes models/model_quant.tflite and scaler params
4) make docker-export # writes export/model_data.h
