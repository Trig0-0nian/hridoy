"""Step 5: export what the browser demo needs into docs/:
  model.json     the final CNN with BatchNorm folded into each conv (float32, base64)
  examples.json  six children from the LOCKED TEST SET (first 10 s of each site), picked to show
                 a caught murmur, a correct all-clear, a missed murmur, a false referral,
                 a re-record and an "Unknown" child, so the demo shows failures as well as wins
  results.json   the evaluation numbers the page displays (copied from results/, never retyped)

    python scripts/05_export_web.py
"""
import base64
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from hridoy import config as C, dsp  # noqa: E402
from hridoy.model import MurmurCNN  # noqa: E402

DOCS = ROOT / "docs"
CLIP_S = 10


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode()


# ---------------- model ----------------
model = MurmurCNN()
model.load_state_dict(torch.load(ROOT / "models" / "cnn_final.pt"))
model.eval()
layers, convs, i = list(model.features), [], 0
while i < len(layers):
    conv, bn = layers[i], layers[i + 1]
    i += 3
    pool = i < len(layers) and isinstance(layers[i], nn.MaxPool2d)
    i += int(pool)
    scale = (bn.weight / torch.sqrt(bn.running_var + bn.eps)).detach()
    w = (conv.weight.detach() * scale[:, None, None, None]).numpy()
    b = (bn.bias.detach() - bn.running_mean * scale).numpy()
    convs.append({"cin": conv.in_channels, "cout": conv.out_channels, "w": b64(w), "b": b64(b), "pool": bool(pool)})
export = {"convs": convs, "head": {"w": b64(model.head.weight.detach().numpy()[0]),
                                   "b": b64(model.head.bias.detach().numpy())}}
with open(DOCS / "model.json", "w") as fh:
    json.dump(export, fh)


@torch.no_grad()
def score_clip(x):
    w = torch.from_numpy(dsp.windows(dsp.log_spectrogram(x))[:, None])
    return float(torch.sigmoid(model(w)).mean())


# ---------------- examples from the locked test set ----------------
rule = json.load(open(ROOT / "results" / "decision_rule.json"))
kids = pd.read_csv(ROOT / "results" / "test_children.csv")
rec = pd.read_csv(ROOT / "cache" / "recordings.csv")


def decide(score, quality):
    return "Refer" if score >= rule["tau_cnn"] else ("Re-record" if quality < rule["q_gate"] else "No murmur found")


def clip_child(pid):
    sites, scores, quals = [], [], []
    for _, r in rec[rec.patient_id == pid].sort_values("file").iterrows():
        sr, raw = wavfile.read(os.path.join(C.DATA_DIR, r["file"]))
        raw = raw[: CLIP_S * sr].astype(np.int16)
        x = raw.astype(np.float64) / 32768.0
        scores.append(score_clip(x)); quals.append(dsp.quality_index(x))
        parts = os.path.basename(r["file"])[:-4].split("_")      # 50743_AV_2 -> site AV, label "AV 2"
        sites.append({"site": parts[1], "label": " ".join(parts[1:]), "pcm16": base64.b64encode(raw.tobytes()).decode(), "n": int(len(raw)),
                      "py_score": round(scores[-1], 4), "py_quality": round(quals[-1], 4)})
    return sites, max(scores), max(quals)


roles = [
    ("caught", "Murmur caught", (kids.Murmur == "Present") & (kids.decision == "Refer")
     & kids["Systolic murmur grading"].isin(["II/VI", "III/VI"])),
    ("clear", "Correct all-clear", (kids.Murmur == "Absent") & (kids.decision == "No murmur found")),
    ("missed", "Murmur missed", (kids.Murmur == "Present") & (kids.decision == "No murmur found")),
    ("false", "False referral", (kids.Murmur == "Absent") & (kids.decision == "Refer")),
    ("rerecord", "Asked to re-record", kids.decision == "Re-record"),
    ("unknown", "Expert could not decide", kids.Murmur == "Unknown"),
]
examples, used = [], set()
for key, title, mask in roles:
    cand = kids[mask & ~kids["Patient ID"].isin(used)].copy()
    if cand.empty:
        print(f"no test child for role '{key}'")
        continue
    cand["dist"] = (cand["score"] - cand["score"].median()).abs()   # a typical case, not the most extreme
    for _, k in cand.sort_values("dist").iterrows():
        sites, s, q = clip_child(int(k["Patient ID"]))
        if decide(s, q) == k["decision"] and len(sites) >= 2:
            examples.append({"key": key, "title": title, "patient_id": int(k["Patient ID"]),
                             "expert": {"murmur": k["Murmur"], "grade": None if pd.isna(k["Systolic murmur grading"]) else k["Systolic murmur grading"],
                                        "outcome": k["Outcome"], "age": None if pd.isna(k["Age"]) else k["Age"]},
                             "full_length": {"score": round(float(k["score"]), 4), "decision": k["decision"]},
                             "clip": {"score": round(s, 4), "quality": round(q, 4), "decision": decide(s, q)},
                             "sites": sites})
            used.add(int(k["Patient ID"]))
            print(f"{key:9s} child {int(k['Patient ID'])}  clip score {s:.3f}  decision {decide(s, q)}")
            break
    else:
        print(f"role '{key}': no child keeps the same decision on a 10 s clip")
with open(DOCS / "examples.json", "w") as fh:
    json.dump(examples, fh)

# ---------------- numbers for the page ----------------
tm = json.load(open(ROOT / "results" / "test_metrics.json"))
fail = pd.read_csv(ROOT / "results" / "failure_analysis.csv")
summary = json.load(open(ROOT / "results" / "data_summary.json"))
page = {"rule": rule, "test": tm["held_out_test"], "cv": tm["cross_validation"],
        "screening": tm["screening_per_100_children"], "decisions": tm["hridoy_decisions_test"],
        "unknown": tm["unknown_children_decisions"], "weighted_accuracy": tm["weighted_accuracy"],
        "ppv": tm["ppv_at_other_prevalences"], "test_children": tm["test_children"],
        "test_counts": tm["test_murmur_counts"], "data": summary,
        "abnormal": tm["abnormal_outcome_children"], "gate": tm["rerecord_gate"],
        "missed": tm["murmur_children_missed"],
        "by_grade": fail[(fail.set == "all_942") & (fail.factor == "Murmur grade (Levine)")].to_dict(orient="records"),
        "by_age": fail[(fail.set == "all_942") & (fail.factor == "Age group")].to_dict(orient="records"),
        "by_quality": fail[(fail.set == "all_942") & (fail.factor == "Recording quality")].to_dict(orient="records")}
def clean(v):
    """JSON has no NaN: turn missing numbers into null so browsers can parse the file."""
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return None if not np.isfinite(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


with open(DOCS / "results.json", "w") as fh:
    json.dump(clean(page), fh, indent=1, allow_nan=False)
print("wrote docs/model.json, docs/examples.json, docs/results.json")
print({p: round(os.path.getsize(DOCS / p) / 1024) for p in ["model.json", "examples.json", "results.json"]}, "KB")
