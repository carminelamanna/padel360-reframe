"""Automatic labels for the ball dataset (to be checked by eye).

Positives: candidates that form a long, regular trajectory (away from the feet).
Negatives: isolated candidates, candidates on feet, or static in the same spot.
Usage: python autolabel.py seg.npz                          -> writes seg_lab.npy (1 ball, 0 no, -1 unsure)
       python autolabel.py seg.npz --grid out.jpg --label 1  (contact sheet to check the labels)
"""
import argparse
from collections import Counter
import numpy as np, cv2

ap = argparse.ArgumentParser()
ap.add_argument("npz"); ap.add_argument("--grid"); ap.add_argument("--label", type=int, default=1)
ap.add_argument("--n", type=int, default=120); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
D = np.load(a.npz); M = D["meta"]
t, x, y, ar, onfoot = M[:, 0], M[:, 1], M[:, 2], M[:, 5], M[:, 6] > 0
frames = np.unique(t); fidx = {v: i for i, v in enumerate(frames)}
fi = np.array([fidx[v] for v in t])
byf = [np.where(fi == i)[0] for i in range(len(frames))]

# static points: same position (8 px) in many frames
key = (np.round(x / 8).astype(int), np.round(y / 8).astype(int))
cnt = Counter(zip(*key)); static = np.array([cnt[(i, j)] > 0.05 * len(frames) for i, j in zip(*key)])
if M.shape[1] > 8: static |= M[:, 8] > 0   # fixed yellow signs / equipment
ok = ~onfoot & ~static
lab = np.full(len(M), -1, np.int8)
active = []; done = []
for f in range(len(frames)):
    cur = [c for c in byf[f] if ok[c]]
    used = set(); nxt = []
    for tr in active:
        p = np.array([[x[c], y[c]] for c in tr["c"][-2:]])
        pred = p[-1] + (p[-1] - p[0] if len(p) > 1 else 0)
        best, bd = None, 1e9
        for c in cur:
            if c in used: continue
            dd = np.hypot(x[c] - pred[0], y[c] - pred[1])
            if dd < bd: best, bd = c, dd
        if best is not None and bd < 30 and np.hypot(x[best] - p[-1][0], y[best] - p[-1][1]) < 90:
            used.add(best); tr["c"].append(best); tr["miss"] = 0; nxt.append(tr); continue
        tr["miss"] += 1
        (nxt if tr["miss"] <= 1 else done).append(tr)
    for c in cur:
        if c not in used: nxt.append({"c": [c], "miss": 0})
    active = nxt
done += active
for tr in done:
    c = np.array(tr["c"])
    if len(c) >= 6:
        steps = np.hypot(np.diff(x[c]), np.diff(y[c]))
        if steps.sum() > 30 and np.median(steps) > 1.5:
            lab[c] = 1
    elif len(c) == 1:
        lab[c] = 0
lab[onfoot | static] = 0
print(f"candidates {len(M)}  ball {np.sum(lab == 1)}  no {np.sum(lab == 0)}  unsure {np.sum(lab == -1)}")
np.save(a.npz.replace(".npz", "_lab.npy"), lab)

if a.grid:
    idx = np.where(lab == a.label)[0]
    rng = np.random.default_rng(a.seed); idx = rng.choice(idx, min(a.n, len(idx)), replace=False)
    tiles = []
    for i in idx:
        im = cv2.resize(D["xc"][i], (96, 96), interpolation=cv2.INTER_NEAREST)
        cv2.circle(im, (48, 48), 14, (0, 0, 255), 1)
        cv2.putText(im, str(i), (2, 10), 0, 0.3, (255, 255, 255), 1); tiles.append(im)
    while len(tiles) % 12: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(a.grid, np.vstack([np.hstack(tiles[r:r + 12]) for r in range(0, len(tiles), 12)]))
    np.save(a.grid + ".idx.npy", idx)
