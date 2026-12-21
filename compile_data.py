"""Turn raw logger files (raw/*.csv) + your labels (events.csv) into dataset.csv,
one row of 22 features per event.

Usage:  python compile_data.py

The feature definitions below MUST match milk_infer.ino (which still needs the BASE_TAIL change):
  baseline = mean of ln(R) over the LAST BASE_TAIL cycles of the baseline phase (the settled level
             just before you place the sensor)
  r(t)     = ln(R(t)) - baseline          (per heater temperature), first SAMPLE_S seconds only
  features per heater temp: min(r), time of min (s), slope of r over the first
                            SLOPE_WIN_S seconds (least squares), mean(r)
  plus mean temperature and mean humidity during the sample phase,
  plus milk_2pct (0 = whole, 1 = 2%), from the milk_type column in events.csv.

Also in this version:
  * Only the first SAMPLE_S seconds (90) of each sample phase are used; the sensor needs the first few
    cycles after placement to adjust, so the later part of the window is the most stable.
  * The first event of every capture session is dropped (DROP_FIRST_EVENT) - in the pilot data it showed
    a huge drop that had nothing to do with the milk. Start each session with a throwaway/reference event.
  * Optional `role` column in events.csv: mark water / empty-glass events as `reference`. Each session's
    reference events give a QC report and `adj_*` columns (event value minus that session's reference).
    The adj_* columns are for analysis only: the device cannot take a water reference at every use.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

GCOLS = ["g200", "g250", "g300", "g350", "g320"]
CLASSES = ["fresh", "turning", "spoiled", "not_milk"]   # order = model output order
BASE_TAIL = 6          # baseline = mean ln(R) of the last BASE_TAIL baseline cycles
SAMPLE_S = 90          # use only the first SAMPLE_S seconds of the sample phase (must match the logger)
SLOPE_WIN_S = 20.0
MIN_BASE_CYCLES = 10   # a full 20 s baseline has about 12 cycles
MIN_SAMPLE_CYCLES = 45 # a full 90 s sample has about 51 (older 60 s captures fall short and are skipped)
DROP_FIRST_EVENT = True

FEATURE_NAMES = [f"{c}_{k}" for c in GCOLS for k in ("min", "tmin", "slope", "mean")] + ["temp_c", "hum", "milk_2pct"]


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
        feats[f"{c}_end"] = r[-5:].mean()          # extra (not a model input): drop at the end of the window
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
    # Events the logger marked as aborted (slide switch turned off mid-event) are dropped entirely.
    aborted = raw.loc[raw["phase"] == "abort", ["session", "event"]].drop_duplicates()
    if len(aborted):
        print(f"ignoring {len(aborted)} aborted event(s): "
              + ", ".join(f"{s}#{e}" for s, e in aborted.itertuples(index=False)))
        key = raw["session"] + "#" + raw["event"].astype(str)
        raw = raw[~key.isin(aborted["session"] + "#" + aborted["event"].astype(str))]
    raw = raw[(raw[GCOLS] > 0).all(axis=1)]
    return raw


def main():
    raw = load_raw()
    rows = []
    first_events = raw.groupby("session")["event"].min().to_dict()
    dropped_first = []
    for (session, event), ev in raw.groupby(["session", "event"]):
        base = ev[ev.phase == "base"]
        samp = ev[ev.phase == "sample"]
        samp = samp[samp["t_ms"] <= (SAMPLE_S + 1) * 1000]       # same window as the logger/device
        if DROP_FIRST_EVENT and event == first_events[session]:
            dropped_first.append(f"{session}#{int(event)}")
            continue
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
    if dropped_first:
        print("dropped the first event of each session (DROP_FIRST_EVENT): " + ", ".join(dropped_first))

    if not os.path.exists("events.csv"):
        sys.exit("events.csv not found - copy events_template.csv to events.csv and fill it in.")
    meta = pd.read_csv("events.csv", dtype={"session": str, "carton": str})
    bad = set(meta["label"]) - set(CLASSES)
    if bad:
        sys.exit(f"Unknown labels in events.csv: {bad}. Allowed: {CLASSES}")

    # Sniff rating: 0 = no significant odor, 1 = ambiguous, 2 = clearly spoiled (blank = not rated)
    if "sniff" in meta.columns:
        sniff = pd.to_numeric(meta["sniff"], errors="coerce")
        bad_rows = meta[meta["sniff"].notna() & ~sniff.isin([0, 1, 2])]
        if len(bad_rows):
            sys.exit("sniff must be 0, 1 or 2 (or blank). Fix: "
                     + ", ".join(f"{r.session}#{r.event}" for r in bad_rows.itertuples()))
        expected = meta["label"].map({"fresh": 0, "turning": 1, "spoiled": 2})
        mismatch = meta[sniff.notna() & expected.notna() & (sniff != expected)]
        if len(mismatch):
            print("\nReview these events - the label and the sniff rating disagree:")
            for r in mismatch.itertuples():
                print(f"  {r.session}#{r.event}: label={r.label}, sniff={r.sniff}")
    for col in ("hours_open", "hours_out"):
        if col in meta.columns:
            num = pd.to_numeric(meta[col], errors="coerce")
            if (num.isna() & meta[col].notna()).any():
                sys.exit(f"{col} must be a number of hours (or blank).")

    if "milk_type" in meta.columns:   # accept friendly spellings such as "2%" or "Whole"
        meta["milk_type"] = (meta["milk_type"].astype(str).str.strip().str.lower()
                             .replace({"2%": "2pct", "2 %": "2pct", "2": "2pct", "two_percent": "2pct",
                                       "whole milk": "whole", "nan": np.nan}))
    if "milk_type" not in meta.columns or meta["milk_type"].isna().any():
        sys.exit("events.csv needs a milk_type on every row: 'whole' or '2pct' "
                 "(for not_milk rows, use the setting the device would have been on).")
    bad_types = set(meta["milk_type"]) - {"whole", "2pct"}
    if bad_types:
        sys.exit(f"Unknown milk_type values: {bad_types}. Allowed: whole, 2pct")

    data = feats.merge(meta, on=["session", "event"], how="inner")
    missing = len(feats) - len(data)
    if missing:
        print(f"warning: {missing} recorded events have no row in events.csv and were dropped")
    dropped_keys = {tuple(x.rsplit("#", 1)) for x in dropped_first}
    meta_keys = set(zip(meta["session"], meta["event"].astype(int).astype(str)))
    unused = len(meta) - len(data) - len(meta_keys & dropped_keys)
    if unused:
        print(f"warning: {unused} rows in events.csv have no matching raw data")

    data["milk_2pct"] = (data["milk_type"] == "2pct").astype(float)

    # Reference events (water / empty glass): QC report and session-adjusted columns (analysis only)
    if "role" in data.columns:
        is_ref = data["role"].astype(str).str.strip().str.lower() == "reference"
        if is_ref.any():
            adj_cols = [f"{g}_{k}" for g in GCOLS for k in ("min", "end")]
            ref_med = data[is_ref].groupby("session")[adj_cols].median()
            for c in adj_cols:
                data["adj_" + c] = data[c] - data["session"].map(ref_med[c])
            print("\nReference events per session (a water or empty glass should show a drop near 0):")
            qc = data[is_ref].groupby("session").agg(n_ref=("event", "size"),
                                                     g200_min=("g200_min", "median"),
                                                     g300_min=("g300_min", "median"))
            print(qc.round(3).to_string())
            for sess, r in qc.iterrows():
                if r["g300_min"] < -0.05:
                    print(f"  warning: {sess} reference drops {r['g300_min']:.3f} at 300 C - the sensor or handling "
                          "is adding a large artifact in that session")
            no_ref = sorted(set(data["session"]) - set(ref_med.index))
            if no_ref:
                print("  sessions with no reference event (adj_ columns left empty):", ", ".join(no_ref))
        data["is_reference"] = is_ref

    # 'group' keeps every event from the same carton on the same side of the train/test split
    data["group"] = data["carton"].fillna("none").astype(str)
    data.loc[data["group"] == "none", "group"] = "none_" + data["session"]

    data.to_csv("dataset.csv", index=False)
    print(f"\nWrote dataset.csv with {len(data)} events, {len(FEATURE_NAMES)} features each.")
    print("\nEvents per class:\n", data["label"].value_counts().to_string())
    print("\nEvents per class and milk type:\n", pd.crosstab(data["label"], data["milk_type"]).to_string())
    print("\nEvents per carton:\n", data.groupby("group").size().to_string())


if __name__ == "__main__":
    main()