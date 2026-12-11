"""Virtual camera director: turns ball and player detections into a camera path (t, yaw, pitch, hfov).

It works offline on the whole clip, like an operator who has already seen the action:
- short ball gaps are filled by interpolation, so a ball crossing to the other side keeps being followed;
- the target includes where the ball will be in the next LOOKAHEAD seconds (the future is known);
- the player hitting the ball must stay in frame whole, racket included (width estimated from box height);
- when ball and player do not fit, the view widens instead of cutting someone out;
- at the end of a point (ball gone) the camera stays on the last play area and the players near it;
- optional "focus" windows keep a person, a group or a fixed view in frame (from the editor's notes).

Usage: python director.py DET.jsonl BALL.jsonl OUT.csv [--sounds S.csv] [--focus white:12:16:50 ...]
Focus syntax (seconds from clip start):
  COLOUR:from:to[:hfov]            follow the player with that shirt colour (white, black, red, teal)
  group:white+black+teal:from:to   keep all those players in frame
  fixed:yaw:pitch:hfov:from:to     fixed view (for someone the detector cannot see, e.g. lying on the floor)
All tuning values can be set per mount in camera.json -> "director".
"""
import argparse, json, os
import numpy as np
import tracks
from common import CAMERA

ap = argparse.ArgumentParser()
ap.add_argument("det"); ap.add_argument("ball"); ap.add_argument("out")
ap.add_argument("--sounds"); ap.add_argument("--fps", type=float, default=25)
ap.add_argument("--focus", nargs="*", default=[], help="colour:from:to[:hfov] (seconds from clip start)")
a = ap.parse_args()

# defaults = approved settings; camera.json "director" overrides them, environment variables override both (tuning)
CFG = dict(center=dict(yaw=0.0, pitch=-11.0, hfov=90.0), min_hfov=65.0, max_hfov=110.0, wide_hfov=110.0,
           margin=15.0, zoom_hfov=50.0, tight_pitch=-7.0, yaw_max=100.0, edge=110.0,
           smooth=0.2, max_speed=400.0, lookahead=0.7, lookbehind=0.3)
_d = CAMERA.get("director", {})
CENTER = {**CFG["center"], **_d.get("center", {})}
for k, v in CFG.items():
    if k != "center": CFG[k] = float(os.environ.get(k.upper(), _d.get(k, v)))
MIN_HFOV, MAX_FOLLOW_HFOV, WIDE_HFOV = CFG["min_hfov"], CFG["max_hfov"], CFG["wide_hfov"]
MARGIN, ZOOM_HFOV, TIGHT_PITCH = CFG["margin"], CFG["zoom_hfov"], CFG["tight_pitch"]
YAW_MAX, EDGE, SMOOTH, MAX_SPEED = CFG["yaw_max"], CFG["edge"], CFG["smooth"], CFG["max_speed"]
LOOKAHEAD, LOOKBEHIND = CFG["lookahead"], CFG["lookbehind"]
GAP_INTERP = 1.5        # s: shorter ball gaps are filled by interpolation

# ---- ball: credible tracks, then gaps filled ------------------------------------------------
tb, B, _ = tracks.per_frame(a.ball, a.det)
dt = float(np.median(np.diff(tb))); n = len(tb)
by = B[:, 0].copy()
by[(B[:, 1] < -70) | (np.abs(by) > 115)] = np.nan
valid = ~np.isnan(by)
idx = np.arange(n)
yb = np.full(n, np.nan)
if valid.any():
    vi = idx[valid]
    yb[valid] = by[valid]
    for i0, i1 in zip(vi[:-1], vi[1:]):
        if i1 - i0 <= 1: continue
        g = (i1 - i0) * dt
        if g <= GAP_INTERP:          # ball lost for a moment: the trajectory continues
            yb[i0:i1 + 1] = np.interp(np.arange(i0, i1 + 1), [i0, i1], [by[i0], by[i1]])
        else:                        # long gap: stay where it was, then move towards where it reappears
            k = max(i0 + 1, i1 - int(0.6 / dt))
            yb[i0:k] = by[i0]
            yb[k:i1 + 1] = np.interp(np.arange(k, i1 + 1), [k, i1], [by[i0], by[i1]])
    yb[:vi[0]] = by[vi[0]]           # before the first ball: where it will appear
    yb[vi[-1]:] = by[vi[-1]]         # end of the point: stay on the last play area
last_ball = idx[valid][-1] if valid.any() else -1

# ---- players (10 fps) -----------------------------------------------------------------------
D = [json.loads(l) for l in open(a.det)]
td = np.array([r["t"] for r in D])
# per player: yaw and half-width with arm and racket (degrees: the closer, the bigger)
PL = [np.array([(y, min(10.0, 0.45 * h + 2)) for c, cf, y, p, h, *_ in r["det"] if c == 0 and cf > 0.3 and abs(y) < 115 and -75 < p < 10]).reshape(-1, 2)
      for r in D]
pidx = np.clip(np.searchsorted(td, tb), 0, len(td) - 1)
# YOLO sometimes misses a player for a frame: merge detections within +-0.4 s
PL = [np.concatenate([PL[j] for j in range(len(PL)) if abs(td[j] - td[i]) <= 0.4]) for i in range(len(PL))]

# fast exchange at the net: the ball crosses the net 2+ times within +-0.8 s
sg = np.sign(np.where(np.abs(by) > 5, by, np.nan))
cross = np.zeros(n); lastsg = 0
for i in range(n):
    if not np.isnan(sg[i]):
        if lastsg and sg[i] != lastsg: cross[i] = 1
        lastsg = sg[i]
w = int(0.8 / dt)
ncross = np.convolve(cross, np.ones(2 * w + 1), "same")

# ---- target per frame -----------------------------------------------------------------------
yaw_t = np.full(n, CENTER["yaw"]); fov_t = np.full(n, CENTER["hfov"]); need_t = np.full(n, 999.0)
lo_t = np.full(n, np.nan); hi_t = np.full(n, np.nan)      # what MUST be in frame (ball + whole players)
PMARG = 3.0                                               # margin beyond the racket
for i in range(n):
    pl = PL[pidx[i]]
    py, pr = (pl[:, 0], pl[:, 1]) if len(pl) else (np.zeros(0), np.zeros(0))
    if np.isnan(yb[i]):
        if len(pl):                  # no ball in the whole clip: all players
            lo, hi = (py - pr).min() - PMARG, (py + pr).max() + PMARG
            yaw_t[i] = np.clip((lo + hi) / 2, -YAW_MAX, YAW_MAX); fov_t[i] = np.clip(hi - lo, MIN_HFOV, WIDE_HFOV)
        continue
    b = yb[i]
    sel = np.zeros(len(py), bool)
    if ncross[i] >= 2:               # volley at the net: players near the net on both sides
        sel = np.abs(py) < 50
    elif len(py):
        d = np.abs(py - b)
        if i > last_ball:            # end of the point: everyone near the last ball
            sel = d < 22
        if not sel.any() and d.min() < 60: sel[d.argmin()] = True   # during the rally: whoever hits
    # the ball now and where it will be soon
    w = yb[max(0, i - int(LOOKBEHIND / dt)): i + int(LOOKAHEAD / dt) + 1]; w = w[~np.isnan(w)]
    bl, bh = (w.min(), w.max()) if len(w) else (b, b)
    if bh - bl > 70: bl, bh = b, b                                   # huge jump: follow only the present
    lo = min([bl - MARGIN] + list(py[sel] - pr[sel] - PMARG))
    hi = max([bh + MARGIN] + list(py[sel] + pr[sel] + PMARG))
    if hi - lo > MAX_FOLLOW_HFOV and sel.sum() > 1:   # too wide: ball + the closest player
        k = np.where(sel)[0][np.abs(py[sel] - b).argmin()]
        lo = min(b - MARGIN, py[k] - pr[k] - PMARG); hi = max(b + MARGIN, py[k] + pr[k] + PMARG)
    c = float(np.clip((lo + hi) / 2, -YAW_MAX, YAW_MAX))
    need = 2 * max(c - lo, hi - c)
    yaw_t[i] = c; need_t[i] = need; lo_t[i], hi_t[i] = lo, hi
    fov_t[i] = float(np.clip(need, MIN_HFOV, WIDE_HFOV))


def gs(x, sec):
    """Centred Gaussian smoothing (looks at the future too)."""
    s = max(sec / dt, 0.5); r = int(3 * s) + 1
    ker = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2); ker /= ker.sum()
    return np.convolve(np.pad(x, r, mode="edge"), ker, "valid")


# zoom widens immediately and tightens slowly: take the maximum in a window before smoothing
wmax = int(0.4 / dt)
fov_m = np.array([fov_t[max(0, i - wmax): i + wmax + 1].max() for i in range(n)])
yaw = gs(yaw_t, SMOOTH)
fov = gs(fov_m, SMOOTH)

# tighter zoom on salient moments (laughs, shouts), only if ball and hitter fit
if a.sounds:
    R = np.genfromtxt(a.sounds, delimiter=",", names=True)
    sc = np.max(np.stack([R[g] for g in R.dtype.names[1:]]), 0)
    thr = max(0.04, 5 * np.median(sc))
    fun = np.zeros(n)
    for tt in R["t"][sc > thr]:
        fun[(tb > tt - 2.0) & (tb < tt + 1.5)] = 1
    fun = gs(fun * (need_t <= ZOOM_HFOV + 4), 0.4)
    fov = fov * (1 - fun) + np.minimum(fov, ZOOM_HFOV) * fun

# ---- focus windows from the editor's notes ---------------------------------------------------
COLOURS = ["white", "black", "red", "teal", "yellow", "blue"]


def shirt(d):
    """Shirt colour of a person detection (thresholds tuned on one match; see docs/method.md)."""
    f = dict(zip(COLOURS, d[5:5 + len(COLOURS)]))
    if not f: return None
    if f["red"] > 0.2: return "red"
    if f["teal"] > 0.12: return "teal"
    if f["white"] > 0.2: return "white"
    if f["black"] > 0.5 and f["white"] < 0.15: return "black"
    return None


def reach(d):
    return min(10.0, 0.45 * d[4] + 2)


clip0 = td[0]
FOCUS = []                        # (weight over time, player pitch) to correct the pitch at the end
for fz in a.focus:
    parts = fz.split(":")
    if parts[0] == "group":
        cols = parts[1].split("+"); f0, f1 = float(parts[2]), float(parts[3])
        T, Y, Pm, Hh = [], [], [], []
        for r in D:
            if not (clip0 + f0 - 1 <= r["t"] <= clip0 + f1 + 1): continue
            g = [d for d in r["det"] if d[0] == 0 and d[1] > 0.25 and shirt(d) in cols]
            if not g: continue
            lo = min(d[2] - reach(d) for d in g) - 4; hi = max(d[2] + reach(d) for d in g) + 4
            fb = min(d[3] for d in g) - 3; ft = max(d[3] + d[4] for d in g) + 3
            vneed = np.degrees(4 * np.arctan(np.tan(np.radians(ft - fb) / 4) * 9 / 16))   # hfov needed for the height
            T.append(r["t"]); Y.append((lo + hi) / 2); Pm.append((fb + ft) / 2); Hh.append(max(hi - lo, vneed))
        if len(T) < 2:
            print("group not found", fz); continue
        Hh = np.array([max(Hh[max(0, j - 5): j + 6]) for j in range(len(Hh))])
        fy = gs(np.interp(tb, T, Y), 0.6); fp = gs(np.interp(tb, T, Pm), 0.6); need = gs(np.interp(tb, T, Hh), 0.6)
        wgt = np.clip(np.minimum(tb - (clip0 + f0), (clip0 + f1) - tb) / 0.6 + 1, 0, 1)
        yaw = yaw * (1 - wgt) + fy * wgt; fov = fov * (1 - wgt) + np.clip(need, 45, 120) * wgt
        FOCUS.append((wgt, fp)); print("group", cols, f"{f0}-{f1}s found in", len(T), "frames"); continue
    if parts[0] == "fixed":
        fyw, fpt, fhv, f0, f1 = map(float, parts[1:6])
        wgt = np.clip(np.minimum(tb - (clip0 + f0), (clip0 + f1) - tb) / 0.4 + 1, 0, 1)
        yaw = yaw * (1 - wgt) + fyw * wgt; fov = fov * (1 - wgt) + fhv * wgt
        FOCUS.append((wgt, np.full(n, fpt))); print("fixed view", fz); continue
    col, f0, f1 = parts[0], float(parts[1]), float(parts[2])
    fh = float(parts[3]) if len(parts) > 3 else 45.0
    T, Y, Pm, Hh = [], [], [], []; prev = None
    for r in D:
        if not (clip0 + f0 - 1 <= r["t"] <= clip0 + f1 + 1): continue
        c = [d for d in r["det"] if d[0] == 0 and d[1] > 0.25 and shirt(d) == col]
        if not c: continue
        d = min(c, key=lambda d: abs(d[2] - prev)) if prev is not None else max(c, key=lambda d: d[5 + COLOURS.index(col)])
        if prev is not None and abs(d[2] - prev) > 25: continue        # unlikely jump: another player
        prev = d[2]
        # whoever stands close (within 20 degrees) stays whole in frame too
        near = [e for e in r["det"] if e[0] == 0 and e[1] > 0.3 and abs(e[2] - d[2]) < 20]
        lo = min(e[2] - reach(e) for e in near + [d]) - 3
        hi = max(e[2] + reach(e) for e in near + [d]) + 3
        T.append(r["t"]); Y.append((lo + hi) / 2); Pm.append(d[3] + d[4] * 0.5); Hh.append(max(d[4], hi - lo))
    if len(T) < 2:
        print("focus: player", col, "not found", fz); continue
    fy = gs(np.interp(tb, T, Y), 0.3); fp = gs(np.interp(tb, T, Pm), 0.4)
    need = gs(np.array([max(Hh[max(0, j - 3): j + 4]) for j in range(len(Hh))])[np.clip(np.searchsorted(T, tb), 0, len(T) - 1)], 0.3)
    wgt = np.clip(np.minimum(tb - (clip0 + f0), (clip0 + f1) - tb) / 0.4 + 1, 0, 1)   # fades in and out in 0.4 s
    yaw = yaw * (1 - wgt) + fy * wgt
    fov = fov * (1 - wgt) + np.maximum(fh, need) * wgt
    FOCUS.append((wgt, fp))
    print("focus", col, f"{f0}-{f1}s", "found in", len(T), "frames")

# speed limit (forwards and backwards, so the camera does not lag behind)
d = MAX_SPEED * dt
for i in range(1, n): yaw[i] = yaw[i - 1] + np.clip(yaw[i] - yaw[i - 1], -d, d)
for i in range(n - 2, -1, -1): yaw[i] = yaw[i + 1] + np.clip(yaw[i] - yaw[i + 1], -d, d)

# final check: if after smoothing and speed limit the ball or a player falls out, widen
FOC = np.zeros(n)
for wgt, _ in FOCUS: FOC = np.maximum(FOC, wgt)
lo_s = np.array([np.nanmin(lo_t[max(0, i - 3): i + 4]) if np.isfinite(lo_t[max(0, i - 3): i + 4]).any() else np.nan for i in range(n)])
hi_s = np.array([np.nanmax(hi_t[max(0, i - 3): i + 4]) if np.isfinite(hi_t[max(0, i - 3): i + 4]).any() else np.nan for i in range(n)])
need_now = 2 * np.nanmax(np.stack([yaw - lo_s, hi_s - yaw]), 0)
need_now = np.where(np.isnan(need_now), 0, np.minimum(need_now, MAX_FOLLOW_HFOV))
need_now = gs(need_now, 0.15)
fov = np.where(FOC > 0.5, fov, np.maximum(fov, need_now))

# keep the frame edge within EDGE degrees (fence below the camera); never tighter than needed: shift instead
fov = np.maximum(np.minimum(fov, 2 * (EDGE - np.abs(yaw))), np.where(FOC > 0.5, 40.0, np.maximum(40.0, need_now)))
yaw = np.clip(yaw, -(EDGE - fov / 2), EDGE - fov / 2)

f01 = np.clip((fov - MIN_HFOV) / max(1e-6, CENTER["hfov"] - MIN_HFOV), 0, 1)
pitch = TIGHT_PITCH * (1 - f01) + CENTER["pitch"] * f01
for wgt, fp in FOCUS:
    pitch = pitch * (1 - wgt) + fp * wgt

# areas outside the lens circles (black corners): shift the view towards the centre until fully covered
import fisheye as F


def covered(yw, pt, hf):
    mxf, myf, mxb, myb, wf = F.make_maps(18, 32, yw, pt, hf, "stereo")
    ok = np.zeros(wf.shape, bool)
    for (mx, my, w), L in (((mxf, myf, wf > 0.01), F.LENS["front"]), ((mxb, myb, wf < 0.99), F.LENS["back"])):
        ok |= w & (np.hypot(mx - L["cx"], my - L["cy"]) <= L["rc"] * 0.985)
    return ok.all()


cache = {}
for i in range(0, n, 3):
    key = (round(yaw[i]), round(pitch[i]), round(fov[i]))
    if key not in cache:
        y = yaw[i]
        for _ in range(30):
            if covered(y, pitch[i], fov[i]): break
            y -= np.sign(y) * 2
        cache[key] = y - yaw[i]
    yaw[i:i + 3] += cache[key]
yaw = gs(yaw, 0.2)

tout = np.arange(tb[0], tb[-1], 1 / a.fps)
with open(a.out, "w") as fo:
    fo.write("t,yaw,pitch,hfov\n")
    for tt in tout:
        fo.write(f"{tt:.3f},{np.interp(tt, tb, yaw):.2f},{np.interp(tt, tb, pitch):.2f},{np.interp(tt, tb, fov):.2f}\n")
print("camera path:", a.out)
