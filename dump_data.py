"""Copy the data logged by milk_infer.ino off the board.

Usage:  python3 dump_device.py /dev/cu.usbmodemXXXX
        (close the Arduino Serial Monitor first - only one program can use the port)
Writes device_raw_log.csv and device_checks.csv in the current folder.
device_raw_log.csv has the same columns as the milk_logger files, so it can be copied into raw/.
"""
import sys
import time

import serial

if len(sys.argv) < 2:
    sys.exit(__doc__)
ser = serial.Serial(sys.argv[1], 115200, timeout=1)
time.sleep(2)
ser.reset_input_buffer()
ser.write(b"d")
files, cur, buf, t0 = {}, None, [], time.time()
while time.time() - t0 < 60:
    line = ser.readline().decode(errors="replace").rstrip("\r\n")
    if line.startswith("# BEGIN "):
        cur, buf = line[8:], []
    elif line.startswith("# END ") and cur:
        files[cur] = buf
        cur = None
        if len(files) == 2:
            break
    elif cur is not None:
        buf.append(line)
for path, name in (("/raw_log.csv", "device_raw_log.csv"), ("/checks.csv", "device_checks.csv")):
    rows = [r for r in files.get(path, []) if r]
    open(name, "w").write("\n".join(rows) + ("\n" if rows else ""))
    print(f"{name}: {max(len(rows) - 1, 0)} data rows")
    