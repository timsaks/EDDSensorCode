#include <Wire.h>
#include <Adafruit_Sensor.h>
#include "Adafruit_BME680.h"

#define SEALEVELPRESSURE_HPA (1013.25)

Adafruit_BME680 bme(&Wire); // I2C (ESP32 default: SDA = 21, SCL = 22)

// ---- Pins: CHANGE THESE to match your wiring ----
// Avoid GPIO 0 (boot strapping pin). Avoid GPIO 34-39 for buttons
// unless you add external pull-ups (they have no internal pull-up).
const int LED_PIN         = 26;
const int PIEZO_PIN       = 27;
const int BUTTON_ONE      = 32;
const int BUTTON_TWO      = 33;
const int BUILT_IN_LED_PIN = 2;

const int ALERT_FREQ = 1600;

// ---- Timing (ms) ----
const unsigned long BLINK_INTERVAL    = 1000;
const unsigned long BME_INTERVAL      = 2000;
const unsigned long DEBOUNCE_MS       = 30;

// ---- Button helper ----
// Buttons wired between the pin and GND, using INPUT_PULLUP.
// Pressed = LOW.
struct Button {
  int pin;
  const char* name;
  bool stableState;          // debounced state (true = pressed)
  bool lastRaw;              // last raw reading
  unsigned long lastChange;  // time raw reading last changed
  unsigned long pressCount;
};

Button btn1 = {BUTTON_ONE, "Button 1", false, false, 0, 0};
Button btn2 = {BUTTON_TWO, "Button 2", false, false, 0, 0};

// Returns true exactly once per press (on the press edge)
bool buttonPressed(Button &b) {
  bool raw = (digitalRead(b.pin) == LOW);
  unsigned long now = millis();

  if (raw != b.lastRaw) {
    b.lastRaw = raw;
    b.lastChange = now;
  }

  if ((now - b.lastChange) > DEBOUNCE_MS && raw != b.stableState) {
    b.stableState = raw;
    if (raw) {
      b.pressCount++;
      return true;
    }
  }
  return false;
}

void beepShort() {
  tone(PIEZO_PIN, ALERT_FREQ, 100);
}

// ---- BME ----
void bmeReadings() {
  if (!bme.performReading()) {
    Serial.println("Failed to perform reading :(");
    return;
  }
  Serial.print("Temperature = ");
  Serial.print(bme.temperature);
  Serial.println(" *C");

  Serial.print("Pressure = ");
  Serial.print(bme.pressure / 100.0);
  Serial.println(" hPa");

  Serial.print("Humidity = ");
  Serial.print(bme.humidity);
  Serial.println(" %");

  Serial.print("Gas = ");
  Serial.print(bme.gas_resistance / 1000.0);
  Serial.println(" KOhms");

  Serial.print("Approx. Altitude = ");
  Serial.print(bme.readAltitude(SEALEVELPRESSURE_HPA));
  Serial.println(" m");
  Serial.println();
}

// ---- Button tests ----
void testButtons() {
  if (buttonPressed(btn1)) {
    Serial.print(btn1.name);
    Serial.print(" pressed (count: ");
    Serial.print(btn1.pressCount);
    Serial.println(")");
    beepShort();  // Button 1 -> tests the piezo
  }

  if (buttonPressed(btn2)) {
    Serial.print(btn2.name);
    Serial.print(" pressed (count: ");
    Serial.print(btn2.pressCount);
    Serial.println(")");
    // Button 2 -> tests the breadboard LED (toggle)
    digitalWrite(LED_PIN, !digitalRead(LED_PIN));
  }

  // Both held at once (catches a button shorted to the other, etc.)
  static bool bothHeld = false;
  bool nowBoth = btn1.stableState && btn2.stableState;
  if (nowBoth && !bothHeld) {
    Serial.println("Both buttons held");
  }
  bothHeld = nowBoth;
}

void setup() {
  Serial.begin(115200);
  while (!Serial);
  Serial.println(F("Hardware test: BME680, LEDs, piezo, buttons"));

  pinMode(BUILT_IN_LED_PIN, OUTPUT);
  pinMode(LED_PIN, OUTPUT);
  pinMode(PIEZO_PIN, OUTPUT);
  pinMode(BUTTON_ONE, INPUT_PULLUP);
  pinMode(BUTTON_TWO, INPUT_PULLUP);

  // Try the default address (0x77), then the alternate (0x76)
  if (!bme.begin() && !bme.begin(0x76)) {
    Serial.println("Could not find a valid BME680 sensor, check wiring!");
    while (1);
  }

  bme.setTemperatureOversampling(BME680_OS_8X);
  bme.setHumidityOversampling(BME680_OS_2X);
  bme.setPressureOversampling(BME680_OS_4X);
  bme.setIIRFilterSize(BME680_FILTER_SIZE_3);
  bme.setGasHeater(320, 150); // 320*C for 150 ms

  Serial.println("Press Button 1 to beep, Button 2 to toggle the LED.");
}

void loop() {
  static unsigned long lastBlink = 0;
  static unsigned long lastBme = 0;
  static bool blinkState = false;
  unsigned long now = millis();

  // Blink the built-in LED without blocking
  if (now - lastBlink >= BLINK_INTERVAL) {
    lastBlink = now;
    blinkState = !blinkState;
    digitalWrite(BUILT_IN_LED_PIN, blinkState);
  }

  // Read the BME on a timer
  if (now - lastBme >= BME_INTERVAL) {
    lastBme = now;
    bmeReadings();
  }

  // Poll buttons every pass through loop()
  testButtons();
}
