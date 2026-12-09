
#include <Arduino_BMI270_BMM150.h>

void setup() {
  Serial.begin(115200);
  while (!Serial);

  if (!IMU.begin()) {
    Serial.println("IMU initialization failed!");
    while (1);
  }

  // CSV column headings
  Serial.println("time_ms,ax,ay,az,gx,gy,gz");
}

void loop() {
  float ax, ay, az;
  float gx, gy, gz;

  // Only record when both measurements are ready
  if (IMU.accelerationAvailable() &&
      IMU.gyroscopeAvailable()) {

    IMU.readAcceleration(ax, ay, az);
    IMU.readGyroscope(gx, gy, gz);

    unsigned long time_ms = millis();

    Serial.print(time_ms);
    Serial.print(",");
    Serial.print(ax, 3);
    Serial.print(",");
    Serial.print(ay, 3);
    Serial.print(",");
    Serial.print(az, 3);
    Serial.print(",");
    Serial.print(gx, 3);
    Serial.print(",");
    Serial.print(gy, 3);
    Serial.print(",");
    Serial.println(gz, 3);
  }
}

