/*
  milk_logger.ino  -  records labeled "events" from a BME688 for the milk spoilage project.

  Board:     Adafruit Feather ESP32-S3 (2MB PSRAM)
  Libraries: Adafruit BME680 Library (works with the BME688), Adafruit Unified Sensor

  The heater keeps cycling between events (readings are discarded), so the sensor plate stays hot and
  every event starts from a stable, warmed-up sensor instead of a cold start. After power-up the sketch
  warms up for WARMUP_S seconds and beeps twice when it is ready; button presses before that are ignored.

  Press the button -> 20 s clean-air baseline (LED blue) -> "# PLACE ON GLASS NOW" (LED red, a
  rising three-note chirp played during the first heater steps, with no pause) -> 90 s sample.
  Serial (115200 baud) prints CSV rows; lines starting with '#' are human-readable comments.

  BASELINE_S, SAMPLE_S, HEATER_TEMPS and HEATER_MS must match milk_infer.ino.
*/
#include <Wire.h>
#include <Adafruit_BME680.h>

// Types must be defined before the first function, or the Arduino prototype generator fails
// with "'Color' does not name a type".
struct Color { uint8_t r, g, b; };

// Pins from the hardware test sketch - change to match your wiring.
const int      BUTTON_PIN   = 5;        // "start" button, wired between pin and GND
const int      PIEZO_PIN    = A0;       // piezo buzzer
const uint32_t BASELINE_S   = 20;
const uint32_t SAMPLE_S     = 90;
const int      N_HEAT       = 5;
const uint16_t HEATER_TEMPS[N_HEAT] = {200, 250, 300, 350, 320};   // deg C
const uint16_t HEATER_MS    = 150;
const uint32_t WARMUP_S     = 600;      // idle heater cycling required after power-up (0 = no warm-up wait)
const int      CUE_FREQ[3]  = {1000, 1400, 1800};   // placement beeps (Hz)

Adafruit_BME680 bme(&Wire);             // I2C, address 0x77 (0x76 is tried as a fallback)
uint32_t eventId = 0;
uint32_t warmStart = 0;                  // millis() when warm-up began
int cueStep = -1;                        // 0-2 while the placement beeps are being played

// Non-blocking beeps: tone() with a duration can block on some ESP32 cores, which would pause the heater
// cycle. startBeep() begins a tone; serviceBeep() (called at every heater step) ends it when it is due.
uint32_t beepOffAt = 0;
void startBeep(int freq, int ms) { tone(PIEZO_PIN, freq); beepOffAt = millis() + ms; }
void serviceBeep() {
  if (beepOffAt && (int32_t)(millis() - beepOffAt) >= 0) { noTone(PIEZO_PIN); beepOffAt = 0; }
}

// The button sets a flag from an interrupt, so a press is never missed while the heater is cycling.
volatile bool buttonFlag = false;
volatile uint32_t lastPressMs = 0;
void IRAM_ATTR onButton() {
  uint32_t now = millis();
  if (now - lastPressMs > 250) { buttonFlag = true; lastPressMs = now; }   // 250 ms debounce
}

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

// One pass through all heater temperatures. Returns false if any reading failed.
bool readCycle(float g[], float &tempC, float &hum) {
  for (int i = 0; i < N_HEAT; i++) {
    serviceBeep();
    if (cueStep >= 0 && cueStep < 3) {           // placement beeps, one per heater step: no pause in the cycle
      startBeep(CUE_FREQ[cueStep], 100);
      cueStep++;
    }
    bme.setGasHeater(HEATER_TEMPS[i], HEATER_MS);
    if (!bme.performReading() || bme.gas_resistance <= 0) return false;
    g[i]  = bme.gas_resistance;
    tempC = bme.temperature;
    hum   = bme.humidity;
  }
  return true;
}

// Idle heater cycle: keeps the sensor plate hot between events. Stops early if the button is pressed.
// Returns the 300 C reading (0 if none) so progress can be shown while warming up.
float idleCycle() {
  float g300 = 0;
  for (int i = 0; i < N_HEAT && !buttonFlag; i++) {
    serviceBeep();
    bme.setGasHeater(HEATER_TEMPS[i], HEATER_MS);
    if (bme.performReading() && HEATER_TEMPS[i] == 300) g300 = bme.gas_resistance;
  }
  return g300;
}

// Runs heater cycles for `seconds`, printing one CSV row per cycle.
// t_ms = milliseconds since the start of this phase, taken at the END of each cycle.
void runPhase(const char *phase, uint32_t seconds) {
  uint32_t start = millis();
  while (millis() - start < seconds * 1000UL) {
    float g[N_HEAT], t = 0, h = 0;
    if (!readCycle(g, t, h)) continue;
    Serial.printf("%lu,%s,%lu,%.2f,%.2f", (unsigned long)eventId, phase,
                  (unsigned long)(millis() - start), t, h);
    for (int i = 0; i < N_HEAT; i++) Serial.printf(",%.0f", g[i]);
    Serial.println();
  }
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
  attachInterrupt(digitalPinToInterrupt(BUTTON_PIN), onButton, FALLING);
  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(PIEZO_PIN, OUTPUT);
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
  warmStart = millis();
  Serial.printf("# heater cycling started - warming up for %lu s before events are accepted\n",
                (unsigned long)WARMUP_S);
}

// One full recorded event: baseline in room air, then the sample over the glass.
void runEvent() {
  eventId++;
  Serial.printf("# event %lu: baseline - keep the sensor in room air\n", (unsigned long)eventId);
  setColor(C_BLUE);                                    // blue = baseline, sensor in room air
  startBeep(1600, 100);                                // acknowledge the button press
  runPhase("base", BASELINE_S);

  setColor(C_RED);                                     // red = place the sensor over the glass now
  Serial.println("# PLACE ON GLASS NOW");
  cueStep = 0;                                         // beeps play during the first heater steps
  runPhase("sample", SAMPLE_S);
  cueStep = -1;

  setColor(C_OFF);
  startBeep(1000, 300);                                // one long beep = event finished
  Serial.println("# done - remove the sensor and let it recover in fresh air");
  buttonFlag = false;                                  // ignore presses made during the event
}

void loop() {
  float g300 = idleCycle();                            // keeps the heater cycling between events

  static bool announcedReady = false;
  static uint32_t lastReport = 0;
  uint32_t warmedS = (millis() - warmStart) / 1000;
  bool ready = warmedS >= WARMUP_S;

  if (millis() - lastReport > 10000) {                 // progress line every 10 s
    lastReport = millis();
    if (!ready) Serial.printf("# warming up: %lu s left (300 C reading = %.0f ohm)\n",
                              (unsigned long)(WARMUP_S - warmedS), g300);
    else        Serial.printf("# ready - idle 300 C reading = %.0f ohm\n", g300);
  }
  if (ready && !announcedReady) {
    announcedReady = true;
    tone(PIEZO_PIN, 1500); delay(120); noTone(PIEZO_PIN); delay(80);
    tone(PIEZO_PIN, 1900); delay(120); noTone(PIEZO_PIN);
    Serial.println("# warm-up complete - press the button to start an event");
  }

  if (buttonFlag) {
    buttonFlag = false;
    if (!ready) {
      Serial.println("# still warming up - wait for the two ready beeps");
      tone(PIEZO_PIN, 500); delay(200); noTone(PIEZO_PIN);
      return;
    }
    runEvent();
  }
}