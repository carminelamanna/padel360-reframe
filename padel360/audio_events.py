"""Find "fun" moments in the audio: laughter, shouts, cheering.

Uses AST (Audio Spectrogram Transformer) fine-tuned on AudioSet, which knows classes such as
Laughter, Shout, Yell, Cheering. Scores every 2 s window with a 0.5 s hop.
Usage: python audio_events.py VIDEO.insv OUT.csv [--start S --dur D]
"""
import argparse, subprocess
import numpy as np, torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification
from common import device

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float, default=0)
a = ap.parse_args()

SR = 16000; dev = device()
cmd = ["ffmpeg", "-v", "error", "-ss", str(a.start)] + (["-t", str(a.dur)] if a.dur else []) + \
      ["-i", a.video, "-map", "0:a", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
x = np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.float32)

name = "MIT/ast-finetuned-audioset-10-10-0.4593"
fe = ASTFeatureExtractor.from_pretrained(name)
model = ASTForAudioClassification.from_pretrained(name).eval().to(dev)
labels = model.config.id2label
GROUPS = {
    "laugh": ["Laughter", "Giggle", "Belly laugh", "Chuckle, chortle", "Snicker", "Baby laughter"],
    "shout": ["Shout", "Yell", "Screaming", "Battle cry", "Children shouting", "Whoop"],
    "cheer": ["Cheering", "Applause", "Crowd"],
}
idx = {g: [i for i, l in labels.items() if l in ls] for g, ls in GROUPS.items()}

WIN, HOP = 2.0, 0.5
starts = np.arange(0, max(0, len(x) / SR - WIN), HOP)
rows = []
B = 16
for k in range(0, len(starts), B):
    chunk = [x[int(s * SR): int((s + WIN) * SR)] for s in starts[k:k + B]]
    inp = fe(chunk, sampling_rate=SR, return_tensors="pt").to(dev)
    with torch.no_grad():
        pr = torch.sigmoid(model(**inp).logits).cpu().numpy()
    for s, p in zip(starts[k:k + B], pr):
        rows.append([a.start + s + WIN / 2] + [float(p[idx[g]].max()) for g in GROUPS])
with open(a.out, "w") as fo:
    fo.write("t," + ",".join(GROUPS) + "\n")
    for r in rows:
        fo.write(",".join(f"{v:.3f}" for v in r) + "\n")
R = np.array(rows)
for j, g in enumerate(GROUPS, 1):
    top = R[np.argsort(-R[:, j])[:5]]
    print(g, [(round(t, 1), round(v, 2)) for t, v in zip(top[:, 0], top[:, j])])
