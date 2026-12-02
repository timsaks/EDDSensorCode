"""Save the logger's serial output to raw/<session>.csv

Usage:  python capture_serial.py PORT SESSION
        python capture_serial.py /dev/ttyACM0 day1      (Windows: COM5, macOS: /dev/cu.usbmodem...)

Requires: pip install pyserial
Use a new SESSION name for every sitting, and don't reset the board mid-session
(event numbers restart at 1 on reset). Press Ctrl+C to stop.
"""
import os
import sys

import serial  # pyserial

HEADER = "event,phase,t_ms,temp_c,hum,g200,g250,g300,g350,g320"


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    port, session = sys.argv[1], sys.argv[2]
    os.makedirs("raw", exist_ok=True)
    path = os.path.join("raw", f"{session}.csv")
    if os.path.exists(path):
        sys.exit(f"{path} already exists - choose a new session name.")

    with serial.Serial(port, 115200, timeout=1) as ser, open(path, "w") as f:
        f.write(HEADER + "\n")
        print(f"Logging to {path}  (Ctrl+C to stop)")
        try:
            while True:
                line = ser.readline().decode(errors="ignore").strip()
                if not line:
                    continue
                if line.startswith("#"):
                    print(line)                      # status messages from the board
                elif line[0].isdigit():
                    f.write(line + "\n")
                    f.flush()
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
