"""Turn raw logger files (raw/*.csv) + your labels (events csv) into dataset.csv,
one row of 22 features per event.

Usage:  python3 compile_data.py [events_file] [raw_folder]
        (defaults: events.csv and raw/)

Feature definitions - milk_infer.ino computes exactly the same numbers:
  baseline = mean of ln(R) over the LAST BASE_TAIL cycles of the baseline phase
             (the settled level just before the sensor is placed over the glass)
  r(t)     = ln(R(t)) - baseline        per heater temperature, first SAMPLE_S seconds only
  per heater temperature (5):  min(r), time of min (s), slope of r over the first SLOPE_WIN_S s
                               (least squares), mean(r)                     -> 20 features
  hum_rise = mean humidity over the last 10 sample cycles - mean humidity over the baseline tail
             (the water-vapor component: the sensor also reacts to humidity)
  milk_2pct = 0 for whole, 1 for 2 % (the milk-type button on the device)

NOT used as model inputs on purpose: absolute room temperature and humidity (room_temp_c, room_hum).
In the pilot data they identified the session/day, so a model could "predict" freshness from the weather
in the room - looking great in testing and failing on any new day. They are still saved in dataset.csv
for inspection.

events file columns: session, event, carton, milk_type (whole / 2pct / 2%), label (fresh, turning,
spoiled, not_milk) and anything else you track. Optional `file` column: the raw file (without .csv) that
holds the event, for when several capture files share one session name. Optional `role` column:
mark water / empty-glass events `reference` for a per-session QC report and adj_* columns.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

GCOLS = ["g200", "g250", "g300", "g350", "g320"]
CLASSES = ["fresh", "turning", "spoiled", "not_milk"]
BASE_TAIL = 6          # baseline = mean ln(R) of the last BASE_TAIL baseline cycles
SAMPLE_S = 90          # use only the first SAMPLE_S seconds of the sample phase (must match the logger)
SLOPE_WIN_S = 20.0
HUM_TAIL = 10          # humidity at the end of the sample = mean of the last HUM_TAIL cycles
MIN_BASE_CYCLES = 10   # a full 20 s baseline has about 12 cycles
MIN_SAMPLE_CYCLES = 45 # a full 90 s sample has about 51 (older 60 s captures fall short and are skipped)
DROP_FIRST_EVENT = False   # the first-event artifact seen in the cold-start data is gone with continuous heating

FEATURE_NAMES = ([f"{c}_{k}" for c in GCOLS for k in ("min", "tmin", "slope", "mean")]
                 + ["hum_rise", "milk_2pct"])


def event_features(base: pd.DataFrame, samp: pd.DataFrame) -> dict:
    t = samp["t_ms"].values / 1000.0
    feats = {}
    for c in GCOLS:
        b = np.log(base[c].values[-BASE_TAIL:]).mean()
        r = np.log(samp[c].values) - b
        win = t <= SLOPE_WIN_S
        slope = np.polyfit(t[win], r[win], 1)[0] if win.sum() >= 3 else 0.0
        feats[f"{c}_min"] = r.min()
        feats[f"{c}_tmin"] = t[r.argmin()]
        feats[f"{c}_slope"] = slope
        feats[f"{c}_mean"] = r.mean()
        feats[f"{c}_end"] = r[-5:].mean()            # extra column (not a model input)
    feats["hum_rise"] = samp["hum"].values[-HUM_TAIL:].mean() - base["hum"].values[-BASE_TAIL:].mean()
    feats["room_temp_c"] = base["temp_c"].values[-BASE_TAIL:].mean()   # extra: NOT a model input
    feats["room_hum"] = base["hum"].values[-BASE_TAIL:].mean()         # extra: NOT a model input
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
    aborted = raw.loc[raw["phase"] == "abort", ["session", "event"]].drop_duplicates()
    if len(aborted):                                  # events cut short in older logger versions
        print(f"ignoring {len(aborted)} aborted event(s)")
        key = raw["session"] + "#" + raw["event"].astype(str)
        raw = raw[~key.isin(aborted["session"] + "#" + aborted["event"].astype(str))]
    return raw[(raw[GCOLS] > 0).all(axis=1)]


def main():
    events_path = sys.argv[1] if len(sys.argv) > 1 else "events.csv"
    raw_dir = sys.argv[2] if len(sys.argv) > 2 else "raw"
    if not os.path.exists(events_path):
        sys.exit(f"{events_path} not found - copy events_template.csv to events.csv and fill it in.")

    # ---------------------------------------------------------------- labels sheet
    meta = pd.read_csv(events_path, dtype={"session": str, "carton": str, "file": str})
    meta["sheet_session"] = meta["session"]
    if "file" in meta.columns:     # explicit raw file for each row (handles reused session names)
        stem = meta["file"].astype(str).str.replace(r"\.csv$", "", regex=True)
        meta["session"] = stem.where(meta["file"].notna(), meta["session"])
    meta["label"] = meta["label"].astype(str).str.strip().str.lower()
    bad = set(meta["label"]) - set(CLASSES)
    if bad:
        sys.exit(f"Unknown labels in {events_path}: {bad}. Allowed: {CLASSES} "
                 "(label water / empty-glass events not_milk).")
    meta["milk_type"] = (meta["milk_type"].astype(str).str.strip().str.lower()
                         .replace({"2%": "2pct", "2 %": "2pct", "2": "2pct", "two_percent": "2pct",
                                   "whole milk": "whole", "nan": np.nan}))
    if meta["milk_type"].isna().any() or set(meta["milk_type"]) - {"whole", "2pct"}:
        sys.exit("milk_type must be 'whole' or '2pct' ('2%' is accepted) on every row - for not_milk rows "
                 "use the setting the device would have been on.")
    if "sniff" in meta.columns:
        sniff = pd.to_numeric(meta["sniff"], errors="coerce")
        bad_rows = meta[meta["sniff"].notna() & ~sniff.isin([0, 1, 2])]
        if len(bad_rows):
            sys.exit("sniff must be 0, 1 or 2 (or blank). Fix: "
                     + ", ".join(f"{r.sheet_session}#{r.event}" for r in bad_rows.itertuples()))
        expected = meta["label"].map({"fresh": 0, "turning": 1, "spoiled": 2})
        mismatch = meta[sniff.notna() & expected.notna() & (sniff != expected)]
        if len(mismatch):
            print("\nReview these events - the label and the sniff rating disagree:")
            for r in mismatch.itertuples():
                print(f"  {r.sheet_session}#{r.event}: label={r.label}, sniff={r.sniff}")

    # ---------------------------------------------------------------- raw events -> features
    raw = load_raw(raw_dir)
    first_events = raw.groupby("session")["event"].min().to_dict()
    rows, skipped = [], []
    for (session, event), ev in raw.groupby(["session", "event"]):
        base = ev[ev.phase == "base"].sort_values("t_ms")
        samp = ev[ev.phase == "sample"].sort_values("t_ms")
        samp = samp[samp["t_ms"] <= (SAMPLE_S + 1) * 1000]       # same window as the logger/device
        if DROP_FIRST_EVENT and event == first_events[session]:
            continue
        for name, part in (("base", base), ("sample", samp)):
            if (np.diff(part["t_ms"].values) <= 0).any():
                sys.exit(f"Duplicate event id in '{session}', event {event} ({name}): the board was probably "
                         "reset mid-session. Use a new session name per capture.")
        if len(base) < MIN_BASE_CYCLES or len(samp) < MIN_SAMPLE_CYCLES:
            skipped.append(f"{session}#{int(event)} ({len(base)} base / {len(samp)} sample cycles)")
            continue
        rows.append({"session": session, "event": int(event), **event_features(base, samp)})
    feats = pd.DataFrame(rows)
    if skipped:
        print("skipped (incomplete or too short): " + "; ".join(skipped))

    data = feats.merge(meta, on=["session", "event"], how="inner")
    labeled = set(zip(meta["session"], meta["event"]))
    unlabeled = [f"{r.session}#{r.event}" for r in feats.itertuples() if (r.session, r.event) not in labeled]
    if unlabeled:
        print(f"warning: {len(unlabeled)} recorded events have no row in {events_path} and were dropped: "
              + ", ".join(unlabeled))
    keys = set(zip(data["session"], data["event"]))
    unused = [f"{r.sheet_session}#{r.event}" for r in meta.itertuples() if (r.session, r.event) not in keys]
    if unused:
        print(f"warning: {len(unused)} rows in {events_path} have no usable raw data: " + ", ".join(unused))

    data["milk_2pct"] = (data["milk_type"] == "2pct").astype(float)

    # Reference events (water / empty glass): QC report and session-adjusted columns (analysis only)
    if "role" in data.columns:
        is_ref = data["role"].astype(str).str.strip().str.lower() == "reference"
        if is_ref.any():
            adj_cols = [f"{g}_{k}" for g in GCOLS for k in ("min", "end")]
            ref_med = data[is_ref].groupby("session")[adj_cols].median()
            for c in adj_cols:
                data["adj_" + c] = data[c] - data["session"].map(ref_med[c])
            print("\nReference events per session:")
            print(data[is_ref].groupby("session").agg(n_ref=("event", "size"), g200_min=("g200_min", "median"),
                                                      g300_min=("g300_min", "median")).round(3).to_string())

    # 'group' keeps every event from the same carton together (used for carton-wise testing)
    data["group"] = data["carton"].fillna("none").astype(str)
    data.loc[data["group"] == "none", "group"] = "none_" + data["session"]

    data.to_csv("dataset.csv", index=False)
    print(f"\nWrote dataset.csv with {len(data)} events, {len(FEATURE_NAMES)} model features each.")
    print("\nEvents per class and milk type:\n", pd.crosstab(data["label"], data["milk_type"]).to_string())
    print("\nEvents per carton and class:\n", pd.crosstab(data["group"], data["label"]).to_string())


if __name__ == "__main__":
    main()