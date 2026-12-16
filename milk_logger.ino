/*
  milk_logger.ino  -  records labeled "events" from a BME688 for the milk spoilage project.

  Board:     Adafruit Feather ESP32-S3 (2MB PSRAM)
  Libraries: Adafruit BME680 Library (works with the BME688), Adafruit Unified Sensor

  Press the button -> 20 s clean-air baseline -> "# PLACE ON GLASS NOW" -> 60 s sample.
  Serial (115200 baud) prints CSV rows; lines starting with '#' are human-readable comments.

  BASELINE_S, SAMPLE_S, HEATER_TEMPS and HEATER_MS must match milk_infer.ino.
*/
#include <Wire.h>
#include <Adafruit_BME680.h>

// Pins from the hardware test sketch - change to match your wiring.
const int      BUTTON_PIN   = 5;        // "start" button, wired between pin and GND
const int      PIEZO_PIN    = A0;       // piezo buzzer
const uint32_t BASELINE_S   = 20;
const uint32_t SAMPLE_S     = 60;
const int      N_HEAT       = 5;
const uint16_t HEATER_TEMPS[N_HEAT] = {200, 250, 300, 350, 320};   // deg C
const uint16_t HEATER_MS    = 150;
const bool     BURN_IN_MODE = false;    // true = run heater cycles forever, no output (new-sensor burn-in)

Adafruit_BME680 bme(&Wire);             // I2C, address 0x77 (0x76 is tried as a fallback)
uint32_t eventId = 0;

// ---------------------------------------------------------------- status LED (same as milk_infer.ino)
// Choose ONE: a 3-pin RGB LED (a ~220 ohm resistor on each color leg) or the board's NeoPixel.
#define LED_RGB_PINS 1
#define LED_NEOPIXEL 2
#define LED_TYPE     LED_RGB_PINS
const int  PIN_R = 9, PIN_G = 10, PIN_B = 11;    // used when LED_TYPE == LED_RGB_PINS
// Polarity: your LED stayed dark while 'on' and lit while 'off', which means it lights when its pin is LOW
// (shared leg to 3.3 V = common ANODE). Run led_test/led_test.ino to confirm. Use false for a true common cathode.
const bool COMMON_ANODE = true;

#if LED_TYPE == LED_NEOPIXEL
  #include <Adafruit_NeoPixel.h>
  Adafruit_NeoPixel pixel(1, PIN_NEOPIXEL, NEO_GRB + NEO_KHZ800);
#endif

struct Color { uint8_t r, g, b; };
const Color C_OFF   = {0, 0, 0};
const Color C_WHITE = {255, 255, 255};
const Color C_RED   = {255, 0, 0};
const Color C_BLUE  = {0, 0, 255};

void ledBegin() {
#if LED_TYPE == LED_NEOPIXEL
  pixel.begin();
  pixel.setBrightness(60);
#else
  pinMode(PIN_R, OUTPUT); pinMode(PIN_G, OUTPUT); pinMode(PIN_B, OUTPUT);
#endif
}

void setColor(const Color &c) {
#if LED_TYPE == LED_NEOPIXEL
  pixel.setPixelColor(0, pixel.Color(c.r, c.g, c.b));
  pixel.show();
#else
  digitalWrite(PIN_R, (c.r > 127) != COMMON_ANODE);
  digitalWrite(PIN_G, (c.g > 127) != COMMON_ANODE);
  digitalWrite(PIN_B, (c.b > 127) != COMMON_ANODE);
#endif
}

const int  PIN_SWITCH = 12;               // slide switch between pin and GND (ON = pin LOW)
const int  SWITCH_ON_LEVEL = LOW;         // use HIGH if your switch connects the pin to 3.3 V instead

// Debounced slide-switch state. Call it often; it updates itself each time.
bool switchIsOn() {
  static bool stable = false, lastRaw = false;
  static unsigned long changedAt = 0;
  bool raw = (digitalRead(PIN_SWITCH) == SWITCH_ON_LEVEL);
  if (raw != lastRaw) { lastRaw = raw; changedAt = millis(); }
  if (millis() - changedAt > 30) stable = raw;
  return stable;
}

// One pass through all heater temperatures. Returns false if any reading failed.
bool readCycle(float g[], float &tempC, float &hum) {
  for (int i = 0; i < N_HEAT; i++) {
    bme.setGasHeater(HEATER_TEMPS[i], HEATER_MS);
    if (!bme.performReading() || bme.gas_resistance <= 0) return false;
    g[i]  = bme.gas_resistance;
    tempC = bme.temperature;
    hum   = bme.humidity;
  }
  return true;
}

// Same "place the sensor now" beeps as milk_infer.ino, so your reaction time is the same
// in training data and in everyday use.
void placeCue() {
  const int f[3] = {1000, 1400, 1800};
  for (int i = 0; i < 3; i++) {
    tone(PIEZO_PIN, f[i], 100);
    delay(140);
  }
}

// Runs heater cycles for `seconds`, printing one CSV row per cycle.
// t_ms = milliseconds since the start of this phase, taken at the END of each cycle.
bool runPhase(const char *phase, uint32_t seconds) {   // false = aborted (switch turned off)
  uint32_t start = millis();
  while (millis() - start < seconds * 1000UL) {
    if (!switchIsOn()) return false;
    float g[N_HEAT], t = 0, h = 0;
    if (!readCycle(g, t, h)) continue;
    Serial.printf("%lu,%s,%lu,%.2f,%.2f", (unsigned long)eventId, phase,
                  (unsigned long)(millis() - start), t, h);
    for (int i = 0; i < N_HEAT; i++) Serial.printf(",%.0f", g[i]);
    Serial.println();
  }
  return true;
}

void setup() {
  Serial.begin(115200);
  delay(1500);                            // native USB: don't block forever waiting for a monitor
#ifdef NEOPIXEL_I2C_POWER
  pinMode(NEOPIXEL_I2C_POWER, OUTPUT);    // some Feather S3 variants gate power to the STEMMA QT port
  digitalWrite(NEOPIXEL_I2C_POWER, HIGH);
  delay(10);
#endif
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(PIEZO_PIN, OUTPUT);
  pinMode(PIN_SWITCH, INPUT_PULLUP);
  ledBegin();
  setColor(C_OFF);

  if (!bme.begin() && !bme.begin(0x76)) {
    Serial.println("# BME688 not found - check wiring / I2C address");
    while (true) delay(1000);
  }
  bme.setTemperatureOversampling(BME680_OS_8X);
  bme.setHumidityOversampling(BME680_OS_2X);
  bme.setPressureOversampling(BME680_OS_NONE);
  bme.setIIRFilterSize(BME680_FILTER_SIZE_3);

  Serial.println("event,phase,t_ms,temp_c,hum,g200,g250,g300,g350,g320");
  Serial.println("# ready - press the button to start an event");
}

void loop() {
  if (!switchIsOn()) {                                 // slide switch OFF: idle and wait
    setColor(C_OFF);
    noTone(PIEZO_PIN);
    delay(20);
    return;
  }

  if (BURN_IN_MODE) {
    float g[N_HEAT], t, h;
    readCycle(g, t, h);
    return;
  }

  if (digitalRead(BUTTON_PIN) == LOW) {
    delay(50);                                         // debounce
    if (digitalRead(BUTTON_PIN) != LOW) return;

    eventId++;
    Serial.printf("# event %lu: baseline - keep the sensor in room air\n", (unsigned long)eventId);
    setColor(C_BLUE);                                  // blue = baseline, sensor in room air
    tone(PIEZO_PIN, 1600, 100);                        // acknowledge the button press
    bool ok = runPhase("base", BASELINE_S);
    if (ok) {
      setColor(C_RED);                                 // red = place the sensor over the glass now
      Serial.println("# PLACE ON GLASS NOW");
      placeCue();
      ok = runPhase("sample", SAMPLE_S);
    }
    if (!ok) {                                         // switch turned off mid-event
      Serial.printf("%lu,abort,0,0,0,0,0,0,0,0\n", (unsigned long)eventId);
      Serial.println("# event aborted (switch turned off) - it will be ignored when compiling");
      setColor(C_OFF);
      while (digitalRead(BUTTON_PIN) == LOW) delay(10);
      return;
    }

    setColor(C_OFF);
    tone(PIEZO_PIN, 1000, 300);                        // one long beep = event finished
    Serial.println("# done - remove the sensor and let it recover in fresh air");
    while (digitalRead(BUTTON_PIN) == LOW) delay(10);  // wait for release
    delay(500);
  }
}