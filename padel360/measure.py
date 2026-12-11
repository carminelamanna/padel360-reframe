"""Measure how much action the director loses: % of frames where the detected ball is out of frame,
and % where the player closest to the ball is cut (with arm and racket).

Frames inside a focus window are excluded: there the editor asked to frame a person, not the ball.
Usage: python measure.py NOTES.json   (uses the *_path_final.csv already computed by assemble.py or tune.py)
Target used on the first matches: ball out <= 5%, player cut <= 10%.
"""
import glob, json, os, sys
import numpy as np
import tracks
from common import CLIPS, WORKDIR

C = json.load(open(WORKDIR / "selected_moments.json"))
N = json.load(open(sys.argv[1]))


def focus_window(f):
    q = f.split(":")
    if q[0] == "fixed": return float(q[4]), float(q[5])
    if q[0] == "group": return float(q[2]), float(q[3])
    return float(q[1]), float(q[2])


tot_b = tot_bo = tot_p = tot_po = 0
for num, note in sorted(N.items()):
    b = glob.glob(str(CLIPS / f"{num}_*_det.jsonl"))[0][:-len("_det.jsonl")]
    c = C[int(num) - 1]; s0 = max(0, c["t"] - c.get("before", 10))
    R = np.genfromtxt(b + "_path_final.csv", delimiter=",", names=True)
    tb, B, _ = tracks.per_frame(b + "_ball.jsonl", b + "_det.jsonl")
    D = [json.loads(l) for l in open(b + "_det.jsonl")]; td = np.array([r["t"] for r in D])
    win = [(s0 + f0, s0 + f1) for f0, f1 in map(focus_window, note.get("focus", []))]
    nb = nbo = npl = npo = 0
    for a, z in note["cuts"]:
        for t, y in zip(tb, B[:, 0]):
            if not (s0 + a <= t < s0 + z) or np.isnan(y): continue
            if any(w0 - 0.4 <= t <= w1 + 0.4 for w0, w1 in win): continue
            k = np.abs(R["t"] - t).argmin(); yw, hf = R["yaw"][k], R["hfov"][k]
            nb += 1; nbo += abs(y - yw) > hf / 2 - 1
            r = D[np.abs(td - t).argmin()]
            pl = [(d[2], min(10, 0.45 * d[4] + 2)) for d in r["det"] if d[0] == 0 and d[1] > 0.3 and -75 < d[3] < 10]
            if pl:
                py, pr = min(pl, key=lambda q: abs(q[0] - y))
                if abs(py - y) < 40:
                    npl += 1; npo += abs(py - yw) + pr > hf / 2
    tot_b += nb; tot_bo += nbo; tot_p += npl; tot_po += npo
    print(f"clip {num}: ball out {100 * nbo / max(1, nb):4.0f}%   hitter cut {100 * npo / max(1, npl):4.0f}%")
print(f"TOTAL: ball out {100 * tot_bo / max(1, tot_b):.0f}%, player cut {100 * tot_po / max(1, tot_p):.0f}%")
