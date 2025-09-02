## Smart Industrial Machine Health Monitor (ESP32)

Edge AI on ESP32 for early failure detection using vibration (MPU6050) and temperature (DS18B20). Sends real-time health status to MQTT (ThingsBoard/Blynk/Mosquitto) and displays local status on OLED. Includes buzzer alert for anomalies.

### Hardware
- **MCU**: ESP32 DevKitC or similar
- **Vibration**: MPU6050 (I2C)
- **Temperature**: DS18B20 (GPIO 4 with 4.7kΩ pull-up to 3.3V)
- **OLED**: SSD1306 128x64 (I2C, addr 0x3C)
- **Buzzer**: Passive buzzer on GPIO 13

I2C pins on ESP32: SDA=21, SCL=22.

### Wiring
- **MPU6050**: VCC=3.3V, GND=GND, SDA=21, SCL=22
- **SSD1306**: VCC=3.3V, GND=GND, SDA=21, SCL=22 (share bus)
- **DS18B20**: DATA=GPIO 4, VCC=3.3V, GND=GND, 4.7kΩ pull-up from DATA to 3.3V
- **Buzzer**: + to GPIO 13, - to GND

### Features
- Wi-Fi + MQTT heartbeat and alerts
- Local OLED status: Normal/Abnormal, Temp, accel/gyro snapshot
- Buzzer beep on anomaly
- Edge inference: heuristic fallback, optional TFLite Micro model

### Build (PlatformIO)
1) Install PlatformIO Core
   - Linux (pipx): `pipx install platformio`
2) Build and upload
```bash
pio run
pio run -t upload
pio device monitor -b 115200
```

### Configure credentials
Edit `include/secrets.h`:
```cpp
static const char* WIFI_SSID = "YOUR_WIFI_SSID";
static const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
static const char* MQTT_BROKER = "BROKER_HOST"; // e.g. test.mosquitto.org or ThingsBoard host
static const uint16_t MQTT_PORT = 1883;
static const char* MQTT_USERNAME = ""; // e.g. ThingsBoard access token
static const char* MQTT_PASSWORD = "";
```

Topics:
- Status: `machine/health/status`
- Alerts: `machine/health/alert`

### MQTT Dashboards
- Mosquitto: subscribe to above topics.
- ThingsBoard:
  - Use device access token as MQTT username.
  - Broker: `mqtt://thingsboard.host:1883` (or TB Cloud). Payload is JSON with `status`, `temp_c`, accel/gyro, and scores.

### Edge Impulse / TFLite Micro Integration
By default, inference uses a heuristic. To enable TensorFlow Lite Micro:
1) Train/export a TFLM `.tflite` (Edge Impulse: Deployment → Arduino Library or TFLite for Microcontrollers C array).
2) Convert to C array and expose in `include/model_data.h`:
```cpp
#if USE_TFLM
extern const unsigned char g_tflm_model_data[];
extern const size_t g_tflm_model_data_len;
#define g_tflm_model g_tflm_model_data
#define g_tflm_model_len g_tflm_model_data_len
#endif
```
3) Place the array definition in a new file, e.g. `src/model_data.cpp`.
4) Enable TFLM in `platformio.ini` by setting `-D USE_TFLM=1` under `build_flags`.
5) Adjust input scaling in `lib/inference/Inference.cpp` to match your training pipeline.

### Multiple Devices
Each ESP32 uses `device_id` derived from MAC. Use it to distinguish devices in your dashboard.

### Notes
- Sampling rate: current loop is ~1 Hz; for richer vibration features, implement buffered windows and FFT/MFCCs before inference.
- Power: Use a stable 5V supply; sensors on 3.3V.

### License
MIT
