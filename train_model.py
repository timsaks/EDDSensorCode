"""Train the milk classifier on dataset.csv and export it for the ESP32.

Usage:  python3 train_model.py
Needs:  pip install numpy pandas scikit-learn tensorflow     (run compile_data.py first)

What it does
  1. HONEST TEST: leave-one-carton-out. Each carton in turn is held out, a model is trained on the other
     cartons, and the held-out carton is predicted. That is the situation on a new carton at home.
     (Splitting events randomly would look far better and mean nothing.)
  2. LEAK CHECK: the same test using only the room's temperature and humidity. If that scores well, fresh
     and aged milk were measured on different days/conditions, which is why those two numbers are NOT
     used as model inputs.
  3. FINAL MODEL: trained on ALL the data (there is no more to collect), quantized to int8 (LiteRT),
     checked against the float model, and written to milk_model_data.h for milk_infer.ino.
  4. Everything printed is also saved to evaluation_report.txt.

Choose what the device reports with CLASS_SCHEME below.
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compile_data import FEATURE_NAMES

# ------------------------------------------------------------------ settings
CLASS_SCHEME = "fresh_vs_notfresh"
# label in dataset.csv -> class the model predicts (labels missing from a scheme are left out).
# Class names must be ones the firmware knows: fresh, turning, spoiled, not_milk.
SCHEMES = {
    # With this data, the only split that beats guessing on unseen cartons. "spoiled" here means
    # "turning or spoiled", i.e. not fresh. Water events are left out.
    "fresh_vs_notfresh": (["fresh", "spoiled"],
                          {"fresh": "fresh", "turning": "spoiled", "spoiled": "spoiled"}),
    "fresh_notfresh_water": (["fresh", "spoiled", "not_milk"],
                             {"fresh": "fresh", "turning": "spoiled", "spoiled": "spoiled", "not_milk": "not_milk"}),
    "three_stage": (["fresh", "turning", "spoiled"],
                    {"fresh": "fresh", "turning": "turning", "spoiled": "spoiled"}),
    "four_class": (["fresh", "turning", "spoiled", "not_milk"],
                   {"fresh": "fresh", "turning": "turning", "spoiled": "spoiled", "not_milk": "not_milk"}),
}
C_REG = 0.3            # regularization strength (smaller = simpler model); the tiny dataset needs it strong
SEED = 0

report = []


def say(text=""):
    print(text)
    report.append(str(text))


def loco(X, y, groups, classes, C):
    """Leave-one-group-out predictions. Returns predicted labels (None where a fold could not be trained)."""
    pred = np.full(len(y), None, dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        if len(set(y[tr])) < 2:
            continue
        m = make_pipeline(StandardScaler(),
                          LogisticRegression(C=C, max_iter=5000, class_weight="balanced"))
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return pred


def summarize(y, pred, groups, classes, title):
    ok = pred != None  # noqa: E711
    yy, pp, gg = y[ok], pred[ok].astype(str), groups[ok]
    cm = confusion_matrix(yy, pp, labels=classes)
    recall = np.divide(cm.diagonal(), cm.sum(1), out=np.zeros(len(classes)), where=cm.sum(1) > 0)
    present = cm.sum(1) > 0
    bal = recall[present].mean()
    chance = 1.0 / present.sum()
    say(f"\n{title}")
    say(f"  balanced accuracy {bal:.2f}   (guessing = {chance:.2f}, n = {len(yy)} events)")
    say("  recall per class: " + ", ".join(f"{c} {r:.2f}" for c, r, p in zip(classes, recall, present) if p))
    say(f"  confusion matrix (rows = true, columns = predicted: {classes})")
    for row in cm:
        say("    " + " ".join(f"{v:4d}" for v in row))
    per = pd.Series((pp == yy), index=gg).groupby(level=0).mean()
    say("  accuracy on each held-out carton: " + ", ".join(f"{g} {a:.2f}" for g, a in per.items()))
    return bal, chance


# ------------------------------------------------------------------ data
df = pd.read_csv("dataset.csv")
classes, mapping = SCHEMES[CLASS_SCHEME]
df["y"] = df["label"].map(mapping)
df = df[df["y"].notna()].reset_index(drop=True)
if df["y"].nunique() < 2:
    sys.exit("Need at least two classes in the data for this CLASS_SCHEME.")
X = df[FEATURE_NAMES].values.astype("float64")
y = df["y"].values
groups = df["group"].values
say(f"CLASS_SCHEME = {CLASS_SCHEME}: classes {classes}")
say(f"{len(df)} events from {df['group'].nunique()} groups: " + ", ".join(f"{k} {v}" for k, v in df['y'].value_counts().items()))

# ------------------------------------------------------------------ 1. honest test
pred = loco(X, y, groups, classes, C_REG)
bal, chance = summarize(y, pred, groups, classes, "1. HONEST TEST - each carton held out in turn, model trained on the others")
if bal < chance + 0.15:
    say("  WARNING: on cartons it has never seen, this model is not reliably better than guessing.")
elif bal < 0.75:
    say("  NOTE: better than guessing, but weak - treat the device's verdict as a hint, never a safety check.")

# ------------------------------------------------------------------ 2. leak check
leak_cols = ["room_temp_c", "room_hum"]
if all(c in df.columns for c in leak_cols):
    pred_leak = loco(df[leak_cols].values.astype("float64"), y, groups, classes, C_REG)
    lb, _ = summarize(y, pred_leak, groups, classes,
                      "2. LEAK CHECK - same test using ONLY the room's temperature and humidity")
    if lb >= bal:
        say("  The room readings alone do as well or better: the classes line up with measurement days/conditions,\n"
            "  so any model that sees them would be cheating. That is why they are not model inputs.")

# ------------------------------------------------------------------ 3. final model on all the data
say("\n3. FINAL MODEL - trained on all the data and exported")
mu = X.mean(axis=0)
sd = X.std(axis=0)
sd = np.where(sd < 1e-6, 1.0, sd)
Xn = ((X - mu) / sd).astype("float32")
class_idx = {c: i for i, c in enumerate(classes)}
yi = np.array([class_idx[v] for v in y])

try:
    import tensorflow as tf
except ImportError:
    open("evaluation_report.txt", "w").write("\n".join(report) + "\n")
    sys.exit("\nTensorFlow is not installed, so the evaluation above is all that was done.\n"
             "Install it (pip install tensorflow; on Python 3.13 use a Python 3.11 or 3.12 environment if the\n"
             "install fails) and run this script again to export the model.")

np.random.seed(SEED)
tf.random.set_seed(SEED)
n_cls = len(classes)
l2 = 1.0 / (2.0 * C_REG * len(Xn))           # same regularization strength as the tests above
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(Xn.shape[1],)),
    tf.keras.layers.Dense(n_cls, activation="softmax",
                          kernel_regularizer=tf.keras.regularizers.l2(l2)),
])
model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
counts = np.bincount(yi, minlength=n_cls).astype(float)
class_weight = {i: float(len(yi) / (n_cls * counts[i])) for i in range(n_cls) if counts[i] > 0}
model.fit(Xn, yi, epochs=600, batch_size=16, class_weight=class_weight, verbose=0)
float_pred = model.predict(Xn, verbose=0).argmax(1)
say(f"  accuracy on the data it was trained on (NOT a test): {(float_pred == yi).mean():.2f}")


def representative():
    for row in Xn[:300]:
        yield [row.reshape(1, -1)]


conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
tflite_bytes = conv.convert()
open("milk_model.tflite", "wb").write(tflite_bytes)

interp = tf.lite.Interpreter(model_content=tflite_bytes)
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
in_scale, in_zp = inp["quantization"]
out_scale, out_zp = out["quantization"]


def predict_int8(x):
    q = np.clip(np.round(x / in_scale + in_zp), -128, 127).astype(np.int8)
    interp.set_tensor(inp["index"], q.reshape(1, -1))
    interp.invoke()
    return (interp.get_tensor(out["index"])[0].astype(np.float32) - out_zp) * out_scale


q_pred = np.array([predict_int8(x).argmax() for x in Xn])
agree = (q_pred == float_pred).mean()
say(f"  int8 model agrees with the float model on {agree:.0%} of the events ({len(tflite_bytes)} bytes)")
if agree < 0.95:
    say("  WARNING: quantization changed noticeably many predictions.")


def floats(a):
    return ", ".join(f"{v:.9e}f" for v in a)


with open("milk_model_data.h", "w") as f:
    f.write("// Generated by train_model.py - do not edit by hand.\n#pragma once\n\n")
    f.write(f"#define N_FEATURES {len(FEATURE_NAMES)}\n#define N_CLASSES {n_cls}\n\n")
    f.write("static const char* const CLASS_NAMES[N_CLASSES] = {"
            + ", ".join(f'"{c}"' for c in classes) + "};\n\n")
    f.write(f"static const float FEATURE_MEAN[N_FEATURES] = {{{floats(mu)}}};\n")
    f.write(f"static const float FEATURE_STD[N_FEATURES]  = {{{floats(sd)}}};\n\n")
    f.write("alignas(16) static const unsigned char milk_model[] = {\n")
    for i in range(0, len(tflite_bytes), 12):
        f.write("  " + ", ".join(f"0x{b:02x}" for b in tflite_bytes[i:i + 12]) + ",\n")
    f.write("};\n")
    f.write(f"static const unsigned int milk_model_len = {len(tflite_bytes)};\n")

say("\nWrote milk_model.tflite and milk_model_data.h - copy milk_model_data.h next to milk_infer.ino.")
open("evaluation_report.txt", "w").write("\n".join(report) + "\n")