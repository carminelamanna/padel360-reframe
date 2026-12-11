"""Build the dataset to train the ball recogniser.

For every candidate (moving yellow blob) it stores:
- a 48x48 "3-frame patch": channels = grey t-1, t, t+1 (it contains the motion)
- the colour patch of frame t (to check it by eye)
- metadata: time, pixel, yaw/pitch, whether it lies on a player's feet, whether it is a static yellow spot
Usage: python build_dataset.py VIDEO.insv OUT.npz --start S --dur D
"""
import argparse, subprocess, sys, time
import numpy as np, cv2
from ultralytics import YOLO
import fisheye as F
from common import HWACCEL, device, model_path

ap = argparse.ArgumentParser()
ap.add_argument("video"); ap.add_argument("out")
ap.add_argument("--start", type=float, default=0); ap.add_argument("--dur", type=float, default=120)
ap.add_argument("--fps", type=float, default=25)
ap.add_argument("--model", default=model_path("yolo11s.pt"))
a = ap.parse_args()
S = 1920; k = 3840 / S; P = 24  # half patch
dev = device()

gy, gx = np.mgrid[0:S, 0:S].astype(np.float32) * k
YAW, PIT = [v.astype(np.float32) for v in F.pixel_to_world(gx, gy)]
area = ((np.abs(YAW) < 115) & (PIT > -80) & (PIT < 35)).astype(np.uint8)   # outside the court too

cmd = ["ffmpeg", "-v", "error", *HWACCEL, "-ss", str(a.start), "-t", str(a.dur),
       "-i", a.video, "-map", "0:1", "-vf", f"fps={a.fps},scale={S}:{S}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=S * S * 3 * 2)
yolo = YOLO(a.model)
ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

buf3 = []; n = 0; t0 = time.time(); feet = []
yfreq = np.zeros((S, S), np.float32)
X3, XC, META = [], [], []
while True:
    b = p.stdout.read(S * S * 3)
    if len(b) < S * S * 3: break
    img = np.frombuffer(b, np.uint8).reshape(S, S, 3)
    if n % 3 == 0:   # players every 3 frames (enough for the feet)
        r = yolo.predict(img, imgsz=S, classes=[0], conf=0.3, device=dev, verbose=False)[0]
        feet = r.boxes.xyxy.cpu().numpy()
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yel = cv2.inRange(hsv, (24, 100, 160), (42, 255, 255))    # bright fluo yellow (the turf is darker)
    yfreq += yel > 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    buf3.append((img, gray, yel, feet))
    if len(buf3) == 3:
        (_, g0, _, _), (im1, g1, y1, ft), (_, g2, _, _) = buf3
        d = cv2.min(cv2.absdiff(g1, g0), cv2.absdiff(g1, g2))
        mov = cv2.dilate((d > 15).astype(np.uint8), ker)
        cand = cv2.morphologyEx(((y1 > 0) & (mov > 0) & (area > 0)).astype(np.uint8), cv2.MORPH_CLOSE, ker)
        nl, lab, st, cen = cv2.connectedComponentsWithStats(cand)
        for j in range(1, nl):
            ar = st[j, cv2.CC_STAT_AREA]
            if not (2 <= ar <= 500): continue
            cx, cy = int(cen[j][0]), int(cen[j][1])
            if cx < P or cy < P or cx >= S - P or cy >= S - P: continue
            onfoot = any(x1 - 4 <= cx <= x2 + 4 and y2 - 0.25 * (y2 - y1) <= cy <= y2 + 6 for x1, y1, x2, y2 in ft)
            inbody = any(x1 <= cx <= x2 and y1 <= cy <= y2 for x1, y1, x2, y2 in ft)
            sl = np.s_[cy - P:cy + P, cx - P:cx + P]
            X3.append(np.stack([g0[sl], g1[sl], g2[sl]], -1))
            XC.append(im1[sl].copy())
            META.append([a.start + (n - 1) / a.fps, cx, cy, YAW[cy, cx], PIT[cy, cx], ar, onfoot, inbody])
        buf3.pop(0)
    n += 1
    if n % 500 == 0:
        print(f"{n} frames, {len(META)} candidates, {n / (time.time() - t0):.1f} fps", file=sys.stderr, flush=True)

static = cv2.dilate((yfreq / max(n, 1) > 0.08).astype(np.uint8), np.ones((7, 7), np.uint8))
META = np.array(META, np.float32).reshape(-1, 8)
fixed = static[META[:, 2].astype(int), META[:, 1].astype(int)] if len(META) else np.zeros(0)
META = np.c_[META, fixed]
np.savez_compressed(a.out, x3=np.array(X3, np.uint8), xc=np.array(XC, np.uint8), meta=META)
print(f"done: {n} frames, {len(META)} candidates in {time.time() - t0:.0f}s", file=sys.stderr)
