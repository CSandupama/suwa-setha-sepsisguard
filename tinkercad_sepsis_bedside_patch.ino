/*
 * ============================================================================
 * SUWA SETHA SEPSISGUARD - IoMT BEDSIDE SENSOR PROTOTYPE (Arduino Uno R3)
 * Inpatient Ward Deterioration Risk Classification & Monitoring Prototype
 * Candidate: CSand (Student ID: E282994) | Unit 47: Emerging Technologies
 * ============================================================================
 *
 * SCOPE & HARDWARE NOTES (BenchTwin / Tinkercad Arduino Uno R3):
 *   - Models 5 hardware-sensed vitals (Scale 1, Room Air=0, Alert=0 subtotal, max 15).
 *     Full 7-parameter UK RCP NEWS2 (+O2, +ACVPU, max 20) is completed in the edge UI.
 *   - 10-bit Uno ADC yields ~0.489 C step on TMP36 (simulated temperature, not clinical core).
 *   - delay(1000) yields an approximate ~1 Hz serial JSON stream (manually imported in PoC).
 *   - BLE 5.3 wireless transport is an architectural target (not wired on Uno R3).
 *
 * HARDWARE PINOUT (Arduino Uno R3):
 *   A0 : TMP36 Simulated Temperature Sensor (Fault <30.0 C or >43.0 C)
 *   A1 : Heart Rate Proxy Potentiometer (45 - 155 bpm)
 *   A2 : SpO2 Oxygen Saturation Proxy Potentiometer (82% - 100%)
 *   A3 : Respiratory Rate Proxy Potentiometer (8 - 34 breaths/min)
 *   A4 : Systolic Blood Pressure Proxy Potentiometer (75 - 165 mmHg)
 *   D8 : Green LED  (Routine Baseline: subtotal 0-4, no single red score)
 *   D9 : Yellow LED (Urgent Watch: subtotal 5-6 or single red parameter +3)
 *   D10: Red LED    (Critical Alert: subtotal >= 7, Shock Index >= 1.10, or Sensor Fault)
 *   D11: Piezo Buzzer (1800 Hz Critical Alert / 2400 Hz TMP36 Fault Tone)
 */

const int PIN_TEMP   = A0;
const int PIN_HR     = A1;
const int PIN_SPO2   = A2;
const int PIN_RR     = A3;
const int PIN_SBP    = A4;

const int PIN_LED_GREEN  = 8;
const int PIN_LED_YELLOW = 9;
const int PIN_LED_RED    = 10;
const int PIN_BUZZER     = 11;

// 5-Parameter NEWS2-Derived Hardware Subtotal (Scale 1; Room Air & Alert assumed on Uno node)
int computeNEWS2(int rr, int spo2, int sbp, int hr, float tempC, bool &hasSingleRed) {
  int score = 0;
  hasSingleRed = false;

  // 1. Respiratory Rate (breaths/min)
  if (rr <= 8 || rr >= 25) { score += 3; hasSingleRed = true; }
  else if (rr >= 21 && rr <= 24) score += 2;
  else if (rr >= 9 && rr <= 11) score += 1;

  // 2. SpO2 Oxygen Saturation (%)
  if (spo2 <= 91) { score += 3; hasSingleRed = true; }
  else if (spo2 >= 92 && spo2 <= 93) score += 2;
  else if (spo2 >= 94 && spo2 <= 95) score += 1;

  // 3. Systolic Blood Pressure (mmHg)
  if (sbp <= 90 || sbp >= 220) { score += 3; hasSingleRed = true; }
  else if (sbp >= 91 && sbp <= 100) score += 2;
  else if (sbp >= 101 && sbp <= 110) score += 1;

  // 4. Heart Rate (bpm)
  if (hr <= 40 || hr >= 131) { score += 3; hasSingleRed = true; }
  else if (hr >= 111 && hr <= 130) score += 2;
  else if ((hr >= 41 && hr <= 50) || (hr >= 91 && hr <= 110)) score += 1;

  // 5. Core Temperature (C) - Rounded to 0.1 C with zero boundary gaps
  float tRound = round(tempC * 10.0) / 10.0;
  if (tRound <= 35.0) { score += 3; hasSingleRed = true; }
  else if (tRound >= 39.1) score += 2;
  else if ((tRound > 35.0 && tRound <= 36.0) || (tRound > 38.0 && tRound < 39.1)) score += 1;

  return score;
}

void setup() {
  Serial.begin(9600);
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_YELLOW, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);

  Serial.println("{\"status\":\"SUWA_SETHA_IOMT_NODE_BOOT\",\"node_id\":\"ANON-PT-4402\",\"bed\":\"Bed-14\"}");
}

void loop() {
  // 1. Read TMP36 Temperature Sensor on A0 with explicit hardware fault detection
  int rawTemp = analogRead(PIN_TEMP);
  float voltage = rawTemp * (5.0 / 1023.0);
  float tempC = round(((voltage - 0.5) * 100.0) * 10.0) / 10.0;
  bool sensorFault = (tempC < 30.0 || tempC > 43.0);

  // 2. Read Physiological Potentiometer Proxies (A1 - A4)
  int hr   = map(analogRead(PIN_HR),   0, 1023, 45, 155);
  int spo2 = map(analogRead(PIN_SPO2), 0, 1023, 82, 100);
  int rr   = map(analogRead(PIN_RR),   0, 1023, 8,  34);
  int sbp  = map(analogRead(PIN_SBP),  0, 1023, 75, 165);

  // 3. Compute Shock Index (HR / SBP) and NEWS2 Score
  float shockIndex = (float)hr / (float)sbp;
  bool hasSingleRed = false;
  int news2 = sensorFault ? -1 : computeNEWS2(rr, spo2, sbp, hr, tempC, hasSingleRed);

  // 4. Trigger Bedside LEDs & Audible Alarm
  String alertState = "STABLE_ROUTINE";
  if (sensorFault) {
    alertState = "HARDWARE_SENSOR_FAULT_TMP36";
    digitalWrite(PIN_LED_GREEN, LOW);
    digitalWrite(PIN_LED_YELLOW, HIGH);
    digitalWrite(PIN_LED_RED, HIGH);
    tone(PIN_BUZZER, 2400, 200);
  } else if (news2 >= 7 || shockIndex >= 1.10) {
    alertState = "STAT_SEPSIS_MET_ALERT";
    digitalWrite(PIN_LED_GREEN, LOW);
    digitalWrite(PIN_LED_YELLOW, LOW);
    digitalWrite(PIN_LED_RED, HIGH);
    tone(PIN_BUZZER, 1800, 350);
  } else if (news2 >= 5 || hasSingleRed || shockIndex >= 0.90) {
    alertState = "URGENT_WARD_REVIEW";
    digitalWrite(PIN_LED_GREEN, LOW);
    digitalWrite(PIN_LED_YELLOW, HIGH);
    digitalWrite(PIN_LED_RED, LOW);
    noTone(PIN_BUZZER);
  } else {
    alertState = "STABLE_ROUTINE";
    digitalWrite(PIN_LED_GREEN, HIGH);
    digitalWrite(PIN_LED_YELLOW, LOW);
    digitalWrite(PIN_LED_RED, LOW);
    noTone(PIN_BUZZER);
  }

  // 5. Transmit JSON Telemetry Packet to Edge Gateway / Streamlit Dashboard
  Serial.print("{\"bed\":\"Bed-14\",\"patient_pseudo_id\":\"ANON-PT-4402\",");
  Serial.print("\"hr\":"); Serial.print(hr); Serial.print(",");
  Serial.print("\"spo2\":"); Serial.print(spo2); Serial.print(",");
  Serial.print("\"rr\":"); Serial.print(rr); Serial.print(",");
  Serial.print("\"sbp\":"); Serial.print(sbp); Serial.print(",");
  Serial.print("\"temp\":"); Serial.print(tempC, 1); Serial.print(",");
  Serial.print("\"sensor_fault\":"); Serial.print(sensorFault ? "true" : "false"); Serial.print(",");
  Serial.print("\"shock_index\":"); Serial.print(shockIndex, 2); Serial.print(",");
  Serial.print("\"news2\":"); Serial.print(news2); Serial.print(",");
  Serial.print("\"single_red\":"); Serial.print(hasSingleRed ? "true" : "false"); Serial.print(",");
  Serial.print("\"alert\":\""); Serial.print(alertState); Serial.println("\"}");

  delay(1000);
}
