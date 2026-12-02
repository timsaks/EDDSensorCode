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

const int      BUTTON_PIN   = 0;        // BOOT button; use another pin wired to GND if you prefer
const uint32_t BASELINE_S   = 20;
const uint32_t SAMPLE_S     = 60;
const int      N_HEAT       = 5;
const uint16_t HEATER_TEMPS[N_HEAT] = {200, 250, 300, 350, 320};   // deg C
const uint16_t HEATER_MS    = 150;
const bool     BURN_IN_MODE = false;    // true = run heater cycles forever, no output (new-sensor burn-in)

Adafruit_BME680 bme;                    // I2C, address 0x77 (use bme.begin(0x76) if jumper closed)
uint32_t eventId = 0;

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
  pinMode(LED_BUILTIN, OUTPUT);

  if (!bme.begin()) {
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
    digitalWrite(LED_BUILTIN, HIGH);
    runPhase("base", BASELINE_S);

    Serial.println("# PLACE ON GLASS NOW");
    runPhase("sample", SAMPLE_S);

    digitalWrite(LED_BUILTIN, LOW);
    Serial.println("# done - remove the sensor and let it recover in fresh air");
    while (digitalRead(BUTTON_PIN) == LOW) delay(10);  // wait for release
    delay(500);
  }
}
