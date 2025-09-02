#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>
#include <Wire.h>
#include <Adafruit_MPU6050.h>
#include <Adafruit_Sensor.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <ArduinoJson.h>
#include <Inference.h>
#include <cstring>

// ---- User config (edit in secrets.h) ----
#include "secrets.h"

// ---- Pins ----
static constexpr int PIN_DS18B20 = 4;         // GPIO 4 with 4.7k pull-up
static constexpr int PIN_BUZZER   = 13;        // GPIO 13
static constexpr int BUZZER_CHANNEL = 0;       // LEDC channel for buzzer
static constexpr int OLED_SCREEN_WIDTH = 128;  // OLED width, in pixels
static constexpr int OLED_SCREEN_HEIGHT = 64;  // OLED height, in pixels

// I2C: SDA=21, SCL=22 default for ESP32

// ---- Globals ----
WiFiClient wifiClient;
PubSubClient mqttClient(wifiClient);
Adafruit_MPU6050 mpu;
OneWire oneWire(PIN_DS18B20);
DallasTemperature sensorsDS18B20(&oneWire);
Adafruit_SSD1306 display(OLED_SCREEN_WIDTH, OLED_SCREEN_HEIGHT, &Wire, -1);

// Inference handled by lib/inference

// ---- MQTT topics ----
static const char* TOPIC_STATUS = "machine/health/status";
static const char* TOPIC_ALERT  = "machine/health/alert";

// ---- Helpers ----
static void showOledLine(int16_t y, const String &text) {
  display.fillRect(0, y, OLED_SCREEN_WIDTH, 10, SSD1306_BLACK);
  display.setCursor(0, y);
  display.print(text);
}

static void oledPrint(const String &l1, const String &l2 = "", const String &l3 = "", const String &l4 = "") {
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(SSD1306_WHITE);
  showOledLine(0, l1);
  showOledLine(12, l2);
  showOledLine(24, l3);
  showOledLine(36, l4);
  display.display();
}

static void connectWiFi() {
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  uint8_t attempts = 0;
  oledPrint("WiFi connecting...", String(WIFI_SSID));
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    attempts++;
  }
  if (WiFi.status() == WL_CONNECTED) {
    oledPrint("WiFi OK", WiFi.localIP().toString());
  } else {
    oledPrint("WiFi FAIL", "Check creds");
  }
}

static void mqttReconnect() {
  if (mqttClient.connected()) return;
  String clientId = String("esp32-health-") + String((uint32_t)ESP.getEfuseMac(), HEX);
  uint8_t attempts = 0;
  while (!mqttClient.connected() && attempts < 10) {
    attempts++;
    if (MQTT_USERNAME && strlen(MQTT_USERNAME) > 0) {
      if (mqttClient.connect(clientId.c_str(), MQTT_USERNAME, MQTT_PASSWORD)) break;
    } else {
      if (mqttClient.connect(clientId.c_str())) break;
    }
    delay(500);
  }
}

static void publishJson(const char* topic, const JsonDocument& doc) {
  char buffer[512];
  size_t n = serializeJson(doc, buffer, sizeof(buffer));
  mqttClient.publish(topic, buffer, n);
}

static bool initMPU6050() {
  if (!mpu.begin()) {
    Serial.println("MPU6050 not found!");
    return false;
  }
  mpu.setAccelerometerRange(MPU6050_RANGE_8_G);
  mpu.setGyroRange(MPU6050_RANGE_500_DEG);
  mpu.setFilterBandwidth(MPU6050_BAND_21_HZ);
  return true;
}

static bool initOLED() {
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("SSD1306 allocation failed");
    return false;
  }
  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);
  display.setTextSize(1);
  display.display();
  return true;
}

static float readTemperatureC() {
  sensorsDS18B20.requestTemperatures();
  float t = sensorsDS18B20.getTempCByIndex(0);
  return t;
}

static void readVibration(float &ax, float &ay, float &az, float &gx, float &gy, float &gz) {
  sensors_event_t a, g, temp;
  mpu.getEvent(&a, &g, &temp);
  ax = a.acceleration.x;
  ay = a.acceleration.y;
  az = a.acceleration.z;
  gx = g.gyro.x;
  gy = g.gyro.y;
  gz = g.gyro.z;
}

static void beep(uint32_t durationMs, uint32_t freq = 2000) {
  ledcWriteTone(BUZZER_CHANNEL, freq);
  delay(durationMs);
  ledcWriteTone(BUZZER_CHANNEL, 0);
}

void setup() {
  pinMode(PIN_BUZZER, OUTPUT);
  digitalWrite(PIN_BUZZER, LOW);
  ledcSetup(BUZZER_CHANNEL, 2000, 8);
  ledcAttachPin(PIN_BUZZER, BUZZER_CHANNEL);

  Serial.begin(115200);
  delay(200);

  Wire.begin();
  initOLED();
  oledPrint("Booting...", "Smart Health Monitor");

  if (!initMPU6050()) {
    oledPrint("MPU6050 Error");
  }
  sensorsDS18B20.begin();

  connectWiFi();

  mqttClient.setServer(MQTT_BROKER, MQTT_PORT);
  mqttReconnect();

  oledPrint("System Ready");
}

void loop() {
  if (WiFi.status() == WL_CONNECTED) {
    if (!mqttClient.connected()) {
      mqttReconnect();
    }
    mqttClient.loop();
  }

  float ax, ay, az, gx, gy, gz;
  readVibration(ax, ay, az, gx, gy, gz);
  float tempC = readTemperatureC();

  float scoreNormal = 0.0f, scoreAbnormal = 0.0f;
  bool isAbnormal = computeHealthScores(ax, ay, az, gx, gy, gz, tempC, scoreNormal, scoreAbnormal);

  if (isAbnormal) {
    beep(200, 2500);
  }

  StaticJsonDocument<256> doc;
  doc["device_id"] = String((uint32_t)ESP.getEfuseMac(), HEX);
  doc["ip"] = WiFi.localIP().toString();
  doc["temp_c"] = tempC;
  doc["ax"] = ax; doc["ay"] = ay; doc["az"] = az;
  doc["gx"] = gx; doc["gy"] = gy; doc["gz"] = gz;
  doc["score_normal"] = scoreNormal;
  doc["score_abnormal"] = scoreAbnormal;
  doc["status"] = isAbnormal ? "Abnormal" : "Normal";

  if (mqttClient.connected()) {
    publishJson(isAbnormal ? TOPIC_ALERT : TOPIC_STATUS, doc);
  }

  String l1 = isAbnormal ? "ABNORMAL!" : "Normal";
  String l2 = String("T=") + String(tempC, 1) + "C";
  String l3 = String("A|") + String(ax,1)+","+String(ay,1)+","+String(az,1);
  String l4 = String("G|") + String(gx,1)+","+String(gy,1)+","+String(gz,1);
  oledPrint(l1, l2, l3, l4);

  delay(1000);
}

