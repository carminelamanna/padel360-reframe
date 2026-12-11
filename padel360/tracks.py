"""Link ball candidates (detect_ball.py) into trajectories and keep only the credible ones.

- drops "static" points (yellow signs, balls lying on the ground): positions that show up too often
- links frame by frame with a constant-velocity prediction
- keeps tracks of at least MIN_LEN frames that really move
- drops candidates on players' feet (shoes with fluo details)
Returns, for each frame, the ball position (yaw, pitch) or NaN.
"""
import json, os
from collections import Counter
import numpy as np

MIN_LEN = 5
GATE = 7.0         # degrees of error allowed against the prediction
MAX_STEP = 14.0    # maximum movement between two frames (degrees)
MIN_PATH = 4.0     # minimum total movement of a track


def load(path):
    P = [json.loads(l) for l in open(path)]
    mpath = path.replace(".jsonl", "_static_yellow.npy")
    M = np.load(mpath) if os.path.exists(mpath) else None
    # format: [yaw, pitch, probability, cx, cy] -> keep only prob > 0.5
    ok = lambda b: (b[2] > 0.5 if b[2] <= 1.0 else True) and (M is None or len(b) < 5 or M[int(b[4]), int(b[3])] == 0)
    return np.array([r["t"] for r in P]), [np.array([b[:2] for b in r["balls"] if ok(b)]).reshape(-1, 2) for r in P]


def tracks(t, C):
    n = len(t)
    cnt = Counter((round(y), round(p)) for c in C for y, p in c)
    static = {k for k, v in cnt.items() if v > 0.03 * n}
    C = [np.array([q for q in c if (round(q[0]), round(q[1])) not in static]).reshape(-1, 2) for c in C]
    active, done = [], []
    for i in range(n):
        used = set(); nxt = []
        for tr in active:
            pts = tr["p"]
            pred = pts[-1] + (pts[-1] - pts[-2] if len(pts) > 1 else 0)
            if len(C[i]):
                d = np.hypot(*(C[i] - pred).T)
                d[list(used)] = 1e9
                j = int(d.argmin())
                if d[j] < GATE and np.hypot(*(C[i][j] - pts[-1])) < MAX_STEP:
                    used.add(j); tr["p"].append(C[i][j]); tr["i"].append(i); tr["miss"] = 0
                    nxt.append(tr); continue
            tr["miss"] += 1
            if tr["miss"] <= 2: nxt.append(tr)
            else: done.append(tr)
        for j, q in enumerate(C[i]):
            if j not in used:
                nxt.append({"p": [q], "i": [i], "miss": 0})
        active = nxt
    done += active
    good = []
    for tr in done:
        p = np.array(tr["p"])
        if len(p) >= MIN_LEN and np.hypot(*np.diff(p, axis=0).T).sum() > MIN_PATH:
            good.append((np.array(tr["i"]), p))
    return good


def drop_feet(t, C, det_path):
    """Drop candidates on players' feet."""
    D = [json.loads(l) for l in open(det_path)]
    td = np.array([r["t"] for r in D])
    feet = [np.array([(y, p) for c, cf, y, p, h, *_ in r["det"] if c == 0]).reshape(-1, 2) for r in D]
    out = []
    for ti, c in zip(t, C):
        f = feet[int(np.abs(td - ti).argmin())]
        if len(c) and len(f):
            keep = [q for q in c if not np.any((np.abs(f[:, 0] - q[0]) < 2.5) &
                                               (q[1] - f[:, 1] > -1.5) & (q[1] - f[:, 1] < 3.0))]
            c = np.array(keep).reshape(-1, 2)
        out.append(c)
    return out


def per_frame(path, det_path=None):
    t, C = load(path)
    if det_path:
        C = drop_feet(t, C, det_path)
    good = tracks(t, C)
    B = np.full((len(t), 2), np.nan)
    for idx, p in good:
        B[idx] = p
    return t, B, good


if __name__ == "__main__":
    import sys
    t, B, good = per_frame(sys.argv[1])
    v = ~np.isnan(B[:, 0])
    print("tracks", len(good), "frames with ball %.0f%%" % (100 * v.mean()),
          "left", (B[v, 0] < -5).sum(), "right", (B[v, 0] > 5).sum())
