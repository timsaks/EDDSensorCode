"""Turn raw logger files (raw/*.csv) + your labels (events.csv) into dataset.csv,
one row of 22 features per event.

Usage:  python compile_data.py

The feature definitions below MUST match milk_infer.ino:
  baseline = mean of ln(R) over the baseline phase, ignoring the first BASE_SKIP cycles
  r(t)     = ln(R(t)) - baseline          (per heater temperature)
  features per heater temp: min(r), time of min (s), slope of r over the first
                            SLOPE_WIN_S seconds (least squares), mean(r)
  plus mean temperature and mean humidity during the sample phase.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

GCOLS = ["g200", "g250", "g300", "g350", "g320"]
CLASSES = ["fresh", "turning", "spoiled", "not_milk"]   # order = model output order
BASE_SKIP = 2          # settling cycles ignored at the start of the baseline
SLOPE_WIN_S = 20.0
MIN_BASE_CYCLES = BASE_SKIP + 3
MIN_SAMPLE_CYCLES = 10

FEATURE_NAMES = [f"{c}_{k}" for c in GCOLS for k in ("min", "tmin", "slope", "mean")] + ["temp_c", "hum"]


def event_features(base: pd.DataFrame, samp: pd.DataFrame) -> dict:
    t = samp["t_ms"].values / 1000.0
    feats = {}
    for c in GCOLS:
        b = np.log(base[c].values[BASE_SKIP:]).mean()
        r = np.log(samp[c].values) - b
        win = t <= SLOPE_WIN_S
        slope = np.polyfit(t[win], r[win], 1)[0] if win.sum() >= 3 else 0.0
        feats[f"{c}_min"] = r.min()
        feats[f"{c}_tmin"] = t[r.argmin()]
        feats[f"{c}_slope"] = slope
        feats[f"{c}_mean"] = r.mean()
    feats["temp_c"] = samp["temp_c"].mean()
    feats["hum"] = samp["hum"].mean()
    return feats


def load_raw(raw_dir="raw") -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(raw_dir, "*.csv")))
    if not files:
        sys.exit(f"No files found in {raw_dir}/ - run capture_serial.py first.")
    frames = []
    for f in files:
        d = pd.read_csv(f)
        d["session"] = os.path.splitext(os.path.basename(f))[0]
        frames.append(d)
    raw = pd.concat(frames, ignore_index=True)
    raw = raw[(raw[GCOLS] > 0).all(axis=1)]
    return raw


def main():
    raw = load_raw()
    rows = []
    for (session, event), ev in raw.groupby(["session", "event"]):
        base = ev[ev.phase == "base"]
        samp = ev[ev.phase == "sample"]
        for name, part in (("base", base), ("sample", samp)):
            if (np.diff(part["t_ms"].values) <= 0).any():
                sys.exit(f"Duplicate event id in session '{session}', event {event} ({name}): "
                         "the board was probably reset mid-session. Use a new session name per capture.")
        if len(base) < MIN_BASE_CYCLES or len(samp) < MIN_SAMPLE_CYCLES:
            print(f"skipping {session} event {event}: too few readings "
                  f"({len(base)} baseline, {len(samp)} sample)")
            continue
        rows.append({"session": session, "event": int(event), **event_features(base, samp)})
    feats = pd.DataFrame(rows)

    if not os.path.exists("events.csv"):
        sys.exit("events.csv not found - copy events_template.csv to events.csv and fill it in.")
    meta = pd.read_csv("events.csv", dtype={"session": str, "carton": str})
    bad = set(meta["label"]) - set(CLASSES)
    if bad:
        sys.exit(f"Unknown labels in events.csv: {bad}. Allowed: {CLASSES}")

    data = feats.merge(meta, on=["session", "event"], how="inner")
    missing = len(feats) - len(data)
    if missing:
        print(f"warning: {missing} recorded events have no row in events.csv and were dropped")
    unused = len(meta) - len(data)
    if unused:
        print(f"warning: {unused} rows in events.csv have no matching raw data")

    # 'group' keeps every event from the same carton on the same side of the train/test split
    data["group"] = data["carton"].fillna("none").astype(str)
    data.loc[data["group"] == "none", "group"] = "none_" + data["session"]

    data.to_csv("dataset.csv", index=False)
    print(f"\nWrote dataset.csv with {len(data)} events, {len(FEATURE_NAMES)} features each.")
    print("\nEvents per class:\n", data["label"].value_counts().to_string())
    print("\nEvents per carton:\n", data.groupby("group").size().to_string())


if __name__ == "__main__":
    main()
